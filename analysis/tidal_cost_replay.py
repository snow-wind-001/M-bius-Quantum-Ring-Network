"""Replay E30 costs using JSON's list representation of immutable receipt tuples."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json

from experiments import tidal_cost as study


def replay(suite) -> None:
    data = json.loads(suite.FILE.read_bytes())
    assert data['inputs'] == suite.inputs()
    assert data['scores'] == study.prior.study.base.paper(suite.PAPER).tolist()
    study.prior.cues()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for seed, arm, result in pool.map(suite.run, [(s, a) for s in suite.SEEDS for a in suite.ARMS]):
            fresh = json.loads(json.dumps(result, allow_nan=False))
            prev = data['rows'][str(seed)][arm]
            assert fresh.keys() == prev.keys()
            for key in prev:
                if key != 'clock':
                    assert fresh[key] == prev[key], (seed, arm, key)
            if arm == suite.ARMS[-1]:
                print(seed, flush=True)
    assert data['inputs'] == suite.inputs()
    print('All game digests, paid bits and non-timing fields reproduced.')


if __name__ == '__main__':
    replay(study)
