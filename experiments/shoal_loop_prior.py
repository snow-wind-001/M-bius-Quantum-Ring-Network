"""Extend E25 directions to the original 80 descriptions without changing E25 outputs."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch

from experiments.shoal_loop_views import OUT, PLAN, NULLS, VIEWS, RANK, ViewEncoder
from mqr.studies.lagoon_loop import TEXTS as OLD
from mqr.studies.shoal_loop import TEXTS

PRIOR = OUT.with_name('shoal_loop_prior.json')


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    texts = sorted(s for group in OLD for s in group)
    frozen = json.loads(OUT.read_text())
    assert tuple(frozen['prompts']) == VIEWS and tuple(frozen['neutral']) == NULLS
    assert frozen['rank'] == RANK and frozen['plan'] == sha256(PLAN.read_bytes()).hexdigest()
    assert len(set(texts)) == 80 and not set(texts) & {s for g in TEXTS for s in g}
    start = perf_counter()
    model = ViewEncoder()
    keys = {}
    for i in range(0, len(texts), 16):
        batch = tuple(texts[i : i + 16])
        keys.update(zip(batch, model.encode(batch).cpu().tolist(), strict=True))
    seconds = perf_counter() - start
    report = dict(
        source=sha256(OUT.read_bytes()).hexdigest(),
        seconds=seconds,
        tokens=model.tokens,
        calibration_tokens=model.ref_tokens,
        peak=torch.cuda.max_memory_allocated(),
        keys=keys,
    )
    PRIOR.write_text(json.dumps(report, allow_nan=False, ensure_ascii=False) + '\n')
    print(seconds, report['peak'], report['tokens'])


if __name__ == '__main__':
    main()
