"""Two sealed E45 Go panels for offline evaluation only."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

from experiments.strait41_data import env, judge

STARTS = {'exam': 9600, 'online': 9840}
PATHS = {k: env.DATA / f'soundings45_{k}.json' for k in STARTS}


def sources() -> dict:
    """Bind the data to the collection protocol, engine and environment."""
    return env.lock(('analysis/soundings45_panel.md', 'experiments/soundings45_panel.py',
                     'experiments/estuary38_board.py', 'experiments/dune_engine.py'))


def digest(rows: list) -> str:
    """Digest the ordered histories, candidates and teacher arrays."""
    return sha256(json.dumps(rows, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def load(part: str) -> list:
    """Return 120 openings × 3 styles in opening-major order for the selected panel."""
    blob = json.loads(PATHS[part].read_bytes())
    rows = blob['panels']
    env.require(blob['inputs'] == sources() and blob['part'] == part
                and blob['base'] == STARTS[part] and len(rows) == 360
                and digest(rows) == blob['payload'], 'invalid E45 panel')
    return rows


def section(start: int, size: int = 30) -> list:
    """Acquire three distinct continuations per opening with a CPU teacher."""
    with env.SayuriGTPClient(*env.discover_sayuri_paths(), board_size=10,
                             threads=1, playouts=1) as engine:
        return [row for i in range(start, start+size) for row in judge.panel(engine, i)]


def main() -> None:
    keys = sources()
    with ProcessPoolExecutor(2) as pool:
        for part, start in STARTS.items():
            if not PATHS[part].exists():
                blocks = pool.map(section, range(start, start+120, 30))
                rows = [row for chunk in blocks for row in chunk]
                env.require(sources() == keys and len(rows) == 360, 'changed collection')
                blob = dict(inputs=keys, part=part, base=start, panels=rows, payload=digest(rows))
                with PATHS[part].open('x') as out:
                    json.dump(blob, out, separators=(',', ':'), allow_nan=False)
            print(part, len(load(part)), flush=True)


if __name__ == '__main__':
    main()
