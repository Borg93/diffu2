"""Transformers' ``no_repeat_ngram_size`` for vLLM: no sequence of N output tokens may occur twice in an answer.

Why: under greedy decoding our reader does not leave a dot leader on some pages (". . . . ." to the
token cap). vLLM's repetition detector ends the whole answer there, so the rest of the page is lost; Transformers'
rule only forbids the token that would repeat an N-gram, so the leader ends and the reading goes on.

    PYTHONPATH=./reader/logitsprocs vllm serve ./reader --logits-processors no_repeat_ngram:NoRepeatNGram ...

N is ``NO_REPEAT_NGRAM`` in the server's environment (default 10); a request may set its own with
``"vllm_xargs": {"no_repeat_ngram_size": N}`` (0 turns it off for that request).

Written for vLLM's Model Runner V2 (``vllm.v1.worker.gpu.sample.logits_processor``) as its built-in bad-words stage
is: one Triton kernel a step, no copy to the host, 256 places of an answer compared by each program. A request's output tokens are
``all_token_ids[slot, prompt_len:total_len]``; with a draft model a request owns one logits row for each drafted
token, the rows lie together, and the drafted tokens of this step are in ``input_ids`` from the request's second row
on. So the rule also holds for drafted tokens. (The first version did the same with a dozen torch calls and three
copies to the host a step: a third slower at one page in flight.)
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext, LogitsProcessor, LogitsProcRequestState

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams

DEFAULT = int(os.environ.get("NO_REPEAT_NGRAM", "10"))


def wanted(sampling_params: SamplingParams) -> int:
    return (sampling_params.extra_args or {}).get("no_repeat_ngram_size", DEFAULT)


class NoRepeatNGram(LogitsProcessor):
    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState):
        self.req_states = req_states
        self.size = UvaBackedTensor(req_states.max_num_reqs, dtype=torch.int32)  # N of each request slot; 0 = off

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        size = wanted(sampling_params)
        if not isinstance(size, int) or size < 0 or size == 1:
            raise ValueError("no_repeat_ngram_size must be 0 (off) or a whole number of 2 or more")

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        self.size.np[req_idx] = wanted(sampling_params)
        return bool(self.size.np[req_idx])

    def apply_staged_writes(self) -> None:
        self.size.copy_to_uva()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if int(self.size.np[ctx.idx_mapping_np].max()) == 0:
            return logits  # no request of this step uses the rule: no kernel launch
        states = self.req_states
        # Every place an earlier N-gram could begin: no more than the longest sequence of the step (its prompt
        # included, so the bound holds whatever the prompt's length), known on the host without a device sync.
        starts = min(int(ctx.seq_lens_upper_bound_np.max()), states.all_token_ids.gpu.shape[1])
        _no_repeat_kernel[(logits.shape[0], triton.cdiv(starts, BLOCK))](
            logits,
            logits.stride(0),
            ctx.expanded_idx_mapping,
            self.size.gpu,
            states.all_token_ids.gpu,
            states.all_token_ids.gpu.stride(0),
            states.prompt_len.gpu,
            states.total_len.gpu,
            ctx.input_ids,
            ctx.expanded_local_pos,
            BLOCK=BLOCK,
        )
        return logits


BLOCK = 256  # places in the answer one kernel program compares at once


@triton.jit
def _no_repeat_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    size_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    total_len_ptr,
    input_ids_ptr,
    expanded_local_pos_ptr,
    BLOCK: tl.constexpr,
):
    """One program for a logits row and BLOCK places in its answer: where the N-1 tokens from a place equal the
    answer's last N-1 tokens, the token that followed them then may not follow now."""
    token_idx = tl.program_id(0).to(tl.int64)
    first = tl.program_id(1) * BLOCK
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    size = tl.load(size_ptr + req_state_idx)
    if size == 0:
        return
    before = size - 1

    pos = tl.load(expanded_local_pos_ptr + token_idx)
    prompt_len = tl.load(prompt_len_ptr + req_state_idx)
    total_len = tl.load(total_len_ptr + req_state_idx)
    output_len = total_len - prompt_len  # tokens kept so far
    effective_len = output_len + pos  # and this step's drafted tokens before this row
    if first + before >= effective_len:  # an earlier N-gram needs a token after its first N-1
        return
    # A token of the answer at place p: kept tokens in all_token_ids; this step's drafted tokens in input_ids, where
    # the request's local position 0 is the last kept token and drafted tokens start at local position 1.
    kept_base = all_token_ids_ptr + req_state_idx * all_token_ids_stride + prompt_len
    drafted_base = input_ids_ptr + (token_idx - pos) + 1 - output_len
    starts = first + tl.arange(0, BLOCK)
    match = starts + before < effective_len
    tail = effective_len - before

    for i in range(before):
        place = starts + i
        kept = tl.load(kept_base + place, mask=match & (place < output_len), other=0)
        drafted = tl.load(drafted_base + place, mask=match & (place >= output_len), other=0)
        last_place = tail + i
        if last_place >= output_len:  # noqa: SIM108 (a Triton kernel: plain branches)
            last = tl.load(drafted_base + last_place)
        else:
            last = tl.load(kept_base + last_place)
        match = match & (tl.where(place < output_len, kept, drafted) == last)

    place = starts + before
    kept = tl.load(kept_base + place, mask=match & (place < output_len), other=0)
    drafted = tl.load(drafted_base + place, mask=match & (place >= output_len), other=0)
    banned = tl.where(place < output_len, kept, drafted).to(tl.int64)
    tl.store(logits_ptr + token_idx * logits_stride + banned, tl.full((BLOCK,), -float("inf"), tl.float32), mask=match)
