"""Replay the two-action streams and all optional diagnostic calibration curricula."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

from experiments import sail_calibration as cal, sail_guard as guard, sail_play as play


def replay() -> dict:
    ref = json.loads(play.OUT.read_bytes())
    new = play.experiment(3)
    for obj in (new,ref):
        for key in ('clean','noisy'):
            for methods in obj[key].values():
                for row in methods.values():
                    del row['ms']
    if new!=ref:
        raise ArithmeticError('Online replay changed')
    status = dict(games=32*2*16*len(play.METHODS),actions=32*2*512*len(play.METHODS),
                  online=sha256(play.OUT.read_bytes()).hexdigest(),ignored=['ms'])
    for name,module in [('calibration',cal),('guard',guard)]:
        ref = json.loads(module.OUT.read_bytes())
        if name=='guard' and json.loads(json.dumps(guard.verify()))!=ref['exact']:
            raise ArithmeticError('Exact census changed')
        with ProcessPoolExecutor(max_workers=3) as pool:
            for seed,new in zip(module.SEEDS,pool.map(module.run,module.SEEDS),strict=True):
                if new!=ref['rows'][str(seed)]:
                    raise ArithmeticError('Calibration replay changed')
        status[name] = dict(seeds=len(module.SEEDS),methods=len(module.MODES),
                            digest=sha256(module.OUT.read_bytes()).hexdigest())
    return status


if __name__=='__main__':
    path = play.ROOT/'analysis/results/sail_replay.json'
    path.write_text(json.dumps(replay(),indent=2)+'\n')
