"""The vLLM no-repeat processor against Transformers' NoRepeatNGramLogitsProcessor, and its cost a step.

A made-up batch in the layout vLLM's Model Runner V2 hands a logits processor: request slots with a prompt, kept
output tokens and this step's drafted tokens; one logits row for the last kept token and one for each drafted token.
For every row the banned tokens must equal Transformers' on that row's history. Then the time of one call at the
shapes of our speed runs. Usage (vLLM's environment, one GPU):

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=runs/htr/hub/logitsprocs python runs/htr/hub/test_no_repeat.py
"""

import random
import time
from types import SimpleNamespace

import no_repeat_ngram as plug
import numpy as np
import torch
from transformers.generation.logits_process import NoRepeatNGramLogitsProcessor

DEVICE = "cuda"; VOCAB = 40; LENGTH = 4096


def batch(requests, vocab, seed):
    """requests: (N, prompt length, kept output tokens, drafted tokens) each; tokens from a few values, so N-grams repeat."""
    rng = random.Random(seed); slots = len(requests) + 3
    tokens = torch.zeros(slots, LENGTH, dtype=torch.int32); prompt = torch.zeros(slots, dtype=torch.int32); total = torch.zeros(slots, dtype=torch.int32)
    order = rng.sample(range(slots), len(requests)); mapping, local, inputs, histories, sizes, bound = [], [], [], [], [], []
    for slot, (size, p, kept, drafted) in zip(order, requests, strict=True):
        answer = [rng.randrange(min(vocab, 4)) for _ in range(kept + drafted)]
        tokens[slot, :p] = torch.tensor([rng.randrange(vocab) for _ in range(p)], dtype=torch.int32)
        tokens[slot, p : p + kept] = torch.tensor(answer[:kept], dtype=torch.int32)
        tokens[slot, p + kept : p + kept + 50] = 1  # what a slot's earlier request left behind: must not be read
        prompt[slot] = p; total[slot] = p + kept; sizes.append((slot, size)); bound.append(p + kept + drafted)
        inputs += [answer[kept - 1] if kept else 0] + answer[kept:]
        for row in range(drafted + 1):
            mapping.append(slot); local.append(row); histories.append((size, answer[: kept + row]))
    states = SimpleNamespace(max_num_reqs=slots, all_token_ids=SimpleNamespace(gpu=tokens.to(DEVICE)), prompt_len=SimpleNamespace(gpu=prompt.to(DEVICE)), total_len=SimpleNamespace(gpu=total.to(DEVICE)))
    ctx = SimpleNamespace(expanded_idx_mapping=torch.tensor(mapping, dtype=torch.int64, device=DEVICE), idx_mapping_np=np.array(order, dtype=np.int64),
                          expanded_local_pos=torch.tensor(local, dtype=torch.int32, device=DEVICE), input_ids=torch.tensor(inputs, dtype=torch.int32, device=DEVICE),
                          seq_lens_upper_bound_np=np.array(bound, dtype=np.int32))
    processor = plug.NoRepeatNGram(None, states)
    for slot, size in sizes:
        processor.add_request(slot, SimpleNamespace(extra_args={"no_repeat_ngram_size": size}))
    processor.apply_staged_writes()
    return processor, ctx, histories


rng = random.Random(0); rows = banned = 0
for seed in range(40):
    requests = [(rng.choice([0, 2, 3, 5, 10, 10]), rng.randrange(1, 9), rng.choice([0, 1, 2, 9, 10, 11, 60, 300]), rng.choice([0, 0, 1, 5, 16])) for _ in range(rng.randrange(1, 12))]
    processor, ctx, histories = batch(requests, VOCAB, seed)
    logits = processor.apply(torch.zeros(len(histories), VOCAB, device=DEVICE), ctx).cpu()
    for row, (size, history) in enumerate(histories):
        want = torch.zeros(1, VOCAB)
        if size and history:
            want = NoRepeatNGramLogitsProcessor(size)(torch.tensor([history]), want)
        assert torch.equal(torch.isinf(logits[row]), torch.isinf(want[0])), (seed, row, size, history[-12:], logits[row].tolist(), want[0].tolist())
        rows += 1; banned += int(torch.isinf(want[0]).sum())
print(f"equal to Transformers on {rows} logits rows ({banned} banned tokens)")

for name, in_flight, kept, drafted in (("1 page in flight, no draft", 1, 450, 0), ("1 page, draft 16", 1, 450, 16), ("64 pages, no draft", 64, 450, 0), ("64 pages, draft 16", 64, 450, 16), ("64 pages of 1,200 tokens, draft 16", 64, 1200, 16)):
    processor, ctx, histories = batch([(10, 4, kept, drafted)] * in_flight, 60000, 1)
    logits = torch.zeros(len(histories), 60000, device=DEVICE)
    for _ in range(20):
        processor.apply(logits, ctx)
    torch.cuda.synchronize(); start = time.perf_counter()
    for _ in range(200):
        processor.apply(logits, ctx)
    torch.cuda.synchronize(); print(f"{name}: {(time.perf_counter() - start) / 200 * 1e6:.0f} microseconds a step ({len(histories)} logits rows)")
