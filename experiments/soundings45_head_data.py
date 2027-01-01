"""Frozen E42 predictions for lightweight E45 calibration on training histories only."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments import crossing42_scale as scale
from experiments.crossing42_predict import Predictor, fit
from mqr.studies.crossing42_shape import enrich

CACHE = Path.home()/'.cache/mqr-soundings45-head'
TRAIN = CACHE/'maps.npy'
OUT = fit.OUT/'soundings45_head_data.json'
BACKBONE = fit.OUT/'crossing42_fit_more.json'
digest = fit.old.digest


def configure() -> None:
    """Use one CPU thread and limit CUDA allocations on the 8 GiB research GPU."""
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.09)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def inputs() -> dict:
    """Before loading the teacher or model, verify the original more training inputs."""
    saved = json.loads(BACKBONE.read_bytes())
    if saved['inputs'] != scale.inputs('more') or saved['mode'] != 'more':
        raise ValueError('changed backbone dependencies')
    return {p.name:digest(p) for p in (BACKBONE, Path(__file__),
                Path('analysis/soundings45_head_plan.md'), Path('experiments/crossing42_predict.py'))}


def training_rows() -> list:
    """This is the exact sequence used for the more fits, without development rows."""
    rows = fit.old.data.load('train') + scale.extra.load()
    if len(rows) != 12960:
        raise ValueError('training set changed')
    return rows


def forecast(histories: list, net: Predictor) -> np.ndarray:
    """Compute [N,3,100] from stone histories alone, using the reference batch size."""
    results = []
    for start in range(0,len(histories),30):
        x = np.stack([enrich(fit.old.tape.encode(h)) for h in histories[start:start+30]])
        _,orbit = net.forecast(torch.tensor(x, device=net.device))
        results.append(orbit.mean(0))
        if (start+30) % 1080 == 0:
            print(start+30, flush=True)
    return np.concatenate(results)


def load() -> np.ndarray:
    """Verify the local cache before using any predictions."""
    saved = json.loads(OUT.read_bytes())
    if inputs() != saved['inputs'] or digest(TRAIN) != saved['maps']:
        raise ValueError('different E45 calibration image')
    maps = np.load(TRAIN, allow_pickle=False)
    if maps.shape != (12960,3,100) or not np.isfinite(maps).all() or np.max(np.abs(maps)) > 1:
        raise ValueError('invalid calibration set')
    return maps


def main() -> None:
    configure()
    keys = inputs()
    CACHE.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    net = Predictor('more','cuda')
    values = forecast([r['history'] for r in training_rows()], net)
    if keys != inputs():
        raise ValueError('dependencies changed')
    if TRAIN.exists():
        np.testing.assert_array_equal(np.load(TRAIN, allow_pickle=False), values)
    else:
        with TRAIN.open('xb') as out:
            np.save(out,values,allow_pickle=False)
    record = dict(inputs=keys, fingerprints=net.fingerprints, maps=digest(TRAIN),
                  rows=len(values), torch=str(torch.__version__))
    if OUT.exists():
        saved = json.loads(OUT.read_bytes())
        assert all(saved[k]==v for k,v in record.items())
    else:
        record.update(seconds=perf_counter()-start, peak=torch.cuda.max_memory_allocated(),
                      reserved=torch.cuda.max_memory_reserved())
        with OUT.open('x') as f:
            json.dump(record,f,indent=1,allow_nan=False)
    np.testing.assert_array_equal(load(),values)
    print('verified',record)


if __name__ == '__main__':
    main()
