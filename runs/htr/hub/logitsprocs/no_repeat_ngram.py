"""Transformers' ``no_repeat_ngram_size`` for vLLM: no sequence of N output tokens may occur twice in an answer.

Why (CURATION E98): under greedy decoding our reader does not leave a dot leader on some pages (". . . . ." to the
token cap). vLLM's repetition detector ends the whole answer there, so the rest of the page is lost; Transformers'
rule only forbids the token that would repeat an N-gram, so the leader ends and the reading goes on.

    PYTHONPATH=runs/htr/hub/logitsprocs vllm serve MODEL --logits-processors no_repeat_ngram:NoRepeatNGram ...

N is ``NO_REPEAT_NGRAM`` in the server's environment (default 10); a request may set its own with
``"vllm_xargs": {"no_repeat_ngram_size": N}`` (0 turns it off for that request).

Written for vLLM's Model Runner V2 (``vllm.v1.worker.gpu.sample.logits_processor``), after its built-in bad-words
stage: a request's output tokens are ``all_token_ids[slot, prompt_len:total_len]``; with a draft model a request owns
one logits row for each drafted token, the rows lie together, and the drafted tokens of this step are in
``input_ids`` from the request's second row on. So the rule also holds for drafted tokens.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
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
        sizes_here = self.size.np[ctx.idx_mapping_np]
        if not sizes_here.any():
            return logits
        states = self.req_states
        slot = ctx.expanded_idx_mapping.long()
        local = ctx.expanded_local_pos.long()  # 0 for the request's first row, k for its k-th drafted token
        prompt = states.prompt_len.gpu[slot].long()
        committed = states.total_len.gpu[slot].long() - prompt  # output tokens already kept
        length = committed + local  # output tokens this row's next token follows
        size = self.size.gpu[slot].long()
        rows = torch.arange(logits.shape[0], device=logits.device)
        longest = int(length.max())
        if longest < 2:
            return logits
        columns = torch.arange(longest, device=logits.device)[None, :]
        tokens = states.all_token_ids.gpu
        kept = tokens[slot[:, None], (prompt[:, None] + columns).clamp(max=tokens.shape[1] - 1)].long()
        drafted_at = ((rows - local)[:, None] + (columns - committed[:, None]) + 1).clamp(0, logits.shape[0] - 1)
        answer = torch.where(columns < committed[:, None], kept, ctx.input_ids.long()[drafted_at])
        answer = answer.masked_fill(columns >= length[:, None], -1)  # past the row's own end: never equal to a token
        for n in {int(s) for s in sizes_here if s}:
            before = n - 1
            act = (size == n) & (length >= n)
            if before >= longest or not bool(act.any()):
                continue
            tail = answer.gather(1, (length[:, None] - before + torch.arange(before, device=logits.device)[None, :]).clamp(min=0))
            windows = answer.unfold(1, before, 1)[:, : longest - before]  # each window has a token after it
            same = (windows == tail[:, None, :]).all(-1)
            same &= torch.arange(longest - before, device=logits.device)[None, :] < (length - before)[:, None]
            same &= act[:, None]
            row, start = same.nonzero(as_tuple=True)
            if row.numel():
                logits[row, answer[row, start + before]] = float("-inf")
        return logits
