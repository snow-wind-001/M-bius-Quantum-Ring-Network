"""Use the exact same experiment with cyclic and centered frozen option scores."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments import buoyant_study as study
from experiments.buoyant_rotate import PATH, PLAN
from mqr.studies.buoyant_agent import Cue
from mqr.studies.buoyant_words import ROOT, OUT, signature

ARMS = study.ARMS + ('uncentered',)
SEEDS = range(27201, 27233)


def inputs() -> dict:
    result = study.inputs()
    for p in (Path(__file__), PLAN, PATH, ROOT/'experiments/buoyant_rotate.py'):
        result[str(p.resolve().relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    return result


@lru_cache(maxsize=2)
def rotated(index: int = 0) -> dict:
    data = json.loads(PATH.read_text())
    assert data['signature'] == signature() and data['plan'] == sha256(PLAN.read_bytes()).hexdigest()
    assert data['source'] == sha256((ROOT/'experiments/buoyant_rotate.py').read_bytes()).hexdigest()
    return {text: Cue(cue.vector, np.asarray(data['rows'][text][index]))
            for text, cue in study.bank().items()}


def run(args: tuple[int, str]) -> tuple:
    """Swap the process-local in-memory options only while running one student."""
    seed, arm = args
    keys = study.bank()
    original = keys.copy()
    new = rotated(int(arm == 'uncentered'))
    try:
        keys.update(new)
        result = study.run((seed, 'static' if arm == 'uncentered' else arm))[-1]
    finally:
        keys.clear()
        keys.update(original)
    return seed, arm, result


def main() -> None:
    h = inputs()
    rotated()
    rotated(1)
    scores, ties = study.paper(seed=2745001)
    data = {seed: {} for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for seed, arm, row in pool.map(run, [(i, a) for i in SEEDS for a in ARMS]):
            data[seed][arm] = row
            if arm == ARMS[-1]:
                print(seed, flush=True)
    assert h == inputs()
    (OUT/'buoyant_followup.json').write_text(json.dumps(dict(inputs=h, scores=scores.tolist(),
        ties=ties.tolist(), rows=data), separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
