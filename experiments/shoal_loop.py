"""Frozen E25 key extraction with the original E24 encoder."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch

from experiments.lagoon_loop import Encoder, PROMPTS, REFERENCE
from mqr.studies.lagoon_loop import TEXTS as OLD
from mqr.studies.shoal_loop import TABLE, TEXTS, signature

PLAN = TABLE.parents[1] / 'shoal_loop_plan.md'
LOCK = '86396a338441ae61c7c6ac5a22a159f5b30a3fdf7dd89b90f444597c53972a86'


def corpus() -> list[str]:
    """Return a deterministic, class-order-independent text sequence."""
    messages = sorted(s for group in TEXTS for s in group)
    if (
        signature() != LOCK
        or len(set(messages)) != 128
        or set(messages) & {s for group in OLD for s in group}
    ):
        raise ValueError('The locked E25 vocabulary changed')
    return messages


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    texts = corpus()
    begin = perf_counter()
    model = Encoder()
    keys = {}
    for pos in range(0, len(texts), 16):
        part = tuple(texts[pos : pos + 16])
        keys.update(zip(part, model.encode(part).cpu().tolist(), strict=True))
    result = dict(
        keys=keys,
        corpus=LOCK,
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        prompts=PROMPTS,
        reference=REFERENCE,
        torch=str(torch.__version__),
        tokens=model.tokens,
        seconds=perf_counter() - begin,
        gpu=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),
    )
    TABLE.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False) + '\n')
    print(result['seconds'], result['peak'], result['tokens'])


if __name__ == '__main__':
    main()
