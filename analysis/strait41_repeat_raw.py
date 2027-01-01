"""Independently re-query the E40B boards at identity and reflected orientation."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re

from mqr.go import GoBoard
from mqr.sayuri import SayuriGTPClient, discover_sayuri_paths

ROOT = Path(__file__).resolve().parents[1]
EXAM = ROOT / 'analysis/results/inlet40_change_exam.json'
RAW = EXAM.with_name('strait41_repeat_raw.json')
SOURCES = ('game/gtp.cc', 'neural/network.cc', 'game/board.h', 'game/symmetry.cc', 'mcts/node.cc')


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def inputs() -> dict:
    paths = {
        'exam': EXAM, 'plan': ROOT / 'analysis/strait41_repeat_plan.md',
        'collector': Path(__file__), **dict(zip(('engine', 'weights'), discover_sayuri_paths())),
        **{f: ROOT / f for f in ('mqr/sayuri.py', 'mqr/go.py')},
        **{f: ROOT / '.external/Sayuri/src' / f for f in SOURCES},
    }
    checks = {key: digest(p) for key, p in paths.items()}
    prior = json.loads(EXAM.read_bytes())['inputs']
    for key in ('engine', 'weights', 'mqr/sayuri.py', 'mqr/go.py'):
        if prior[key] != checks[key]:
            raise ValueError(key)
    return checks


def point(p: int) -> str:
    """Map [0, 100] to top-down GTP without the project coordinate helper."""
    if not 0 <= p <= 100:
        raise ValueError('point')
    return 'pass' if p == 100 else 'ABCDEFGHJK'[p % 10] + str(10 - p // 10)


def parse(text: str) -> list[int]:
    """Read ownership in integer millionths without binary floating-point."""
    rows = text.split('ownership:')[-1].strip().splitlines()
    if 'ownership:' not in text or len(rows) != 10:
        raise ValueError('field required')
    result = []
    for row in rows:
        tokens = row.split()
        if len(tokens) != 10:
            raise ValueError('wrong width')
        for token in tokens:
            if not re.fullmatch(r'-?[01]\.\d{6}', token):
                raise ValueError('unexpected precision')
            value = int(token.replace('.', ''))
            if abs(value) > 1_000_000:
                raise ValueError('range')
            result.append(value)
    return result


def collect(start: int) -> list:
    previous = json.loads(EXAM.read_bytes())['panels']
    result = []
    with SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1) as e:
        for j in range(start, len(previous), 2):
            history = previous[j]['history']
            grids = []
            for delay in (0, 4, 8):
                b = GoBoard(10)
                e.command('clear_board')
                for i, p in enumerate(history[:len(history)-delay]):
                    b.play(p)
                    e.command(f'play {"white" if i % 2 else "black"} {point(p)}')
                if b.to_play != 1 or b.game_over:
                    raise ValueError('black to play expected')
                stones = [{'black': 1, 'white': -1, 'empty': 0}[e.command('color ' + point(p))]
                          for p in range(100)]
                if stones != b.board:
                    raise ValueError('inconsistent GTP state')
                row = dict(stones=stones, player=b.to_play, raw=parse(e.command('sayuri-raw_nn')),
                           reflected=parse(e.command('sayuri-raw_nn 1')))
                if not delay and j % 30 == 0:
                    e.command('play black pass')
                    row['white'] = parse(e.command('sayuri-raw_nn'))
                grids.append(row)
            result.append(dict(index=j, engine=e.engine_version, grids=grids))
            if j % 60 in (0, 1):
                print(j, flush=True)
    return result


if __name__ == '__main__':
    keys = inputs()
    if not RAW.exists():
        with ProcessPoolExecutor(2) as pool:
            cases = [item for chunk in pool.map(collect, (0, 1)) for item in chunk]
        if keys != inputs():
            raise ValueError('input changed')
        with RAW.open('x') as f:
            json.dump(dict(inputs=keys, cases=sorted(cases, key=lambda r: r['index'])), f,
                      separators=(',', ':'))
    records = json.loads(RAW.read_bytes())
    assert records['inputs'] == keys and [r['index'] for r in records['cases']] == list(range(360))
    print('verified', digest(RAW))
