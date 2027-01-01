"""Collect the single sealed E46 Go panel. No learner imports or tuning."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json

from experiments.soundings45_panel import digest, env, section

NAME = 'e46_online'
INDICES = range(12480, 12600)
OUT = env.DATA / 'strait46_panel.json'
PATHS = {NAME: OUT}


def sources() -> dict:
    """Bind the teacher, samplers and contract to the records."""
    return env.lock(('analysis/strait46_panel.md', 'experiments/strait46_panel.py',
                     'experiments/soundings45_panel.py', 'experiments/estuary38_board.py',
                     'experiments/inlet40_change_panel.py', 'experiments/dune_engine.py'))


def load(part: str = NAME) -> list:
    """Read 360 ordered histories, with dependencies and payload checked."""
    blob = json.loads(OUT.read_bytes())
    rows = blob['panels']
    env.require(blob['part'] == part == NAME and blob['base'] == INDICES.start
                and blob['inputs'] == sources() and len(rows) == 3*len(INDICES)
                and digest(rows) == blob['payload'], 'invalid E46 panel')
    return rows


def main() -> None:
    if not OUT.exists():
        keys = sources()
        rows = []
        with ProcessPoolExecutor(2) as pool:
            for batch in pool.map(section, range(INDICES.start, INDICES.stop, 30)):
                rows.extend(batch)
                print(len(rows), 'histories', flush=True)
        env.require(keys == sources() and len(rows) == 360, 'changed collection')
        blob = dict(part=NAME, base=INDICES.start, inputs=keys, panels=rows, payload=digest(rows))
        with OUT.open('x') as f:
            json.dump(blob, f, separators=(',', ':'), allow_nan=False)
    print(NAME, len(load()))


if __name__ == '__main__':
    main()
