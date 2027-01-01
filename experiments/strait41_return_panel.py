"""Independent E41D examination. Never opened by any acting learner."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json

from experiments.strait41_data import env, judge

OUT = env.DATA / 'strait41_return_exam.json'


def sources() -> dict:
    return env.lock(('analysis/strait41_return_plan.md','experiments/strait41_return_panel.py',
                     'experiments/estuary38_board.py'))


def load() -> list:
    d = json.loads(OUT.read_bytes())
    env.require(d['inputs'] == sources() and len(d['panels']) == 360,'exam')
    return d['panels']


def section(start: int) -> list:
    with env.SayuriGTPClient(*env.discover_sayuri_paths(), board_size=10, threads=1, playouts=1) as e:
        return [r for i in range(start, start+40) for r in judge.panel(e, i)]


if __name__ == '__main__':
    if not OUT.exists():
        keys = sources()
        with ProcessPoolExecutor(3) as pool:
            rows = [r for part in pool.map(section, [4080,4120,4160]) for r in part]
        env.require(sources() == keys, 'changed')
        with OUT.open('x') as f:
            json.dump(dict(inputs=keys,panels=rows),f,separators=(',',':'))
    print(len(load()))
