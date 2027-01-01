"""One paid intervention on a copy of each observed second-question state."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from experiments import quay44_run as run
from experiments.crossing42_run import judge
from mqr.studies.quay44_student import actor, require

DIR = run.ref.env.DATA/'quay44_forks'
MODES = ('target', 'joint', 'target_shift', 'joint_shift')


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def intervention(log: dict, tasks: list, source: str, engine=None, saved: list | None = None,
                 observer=None) -> list:
    """Only the factual branch is sealed. The alternative never observes tomorrow's state."""
    primary = source.split('_')[0]
    other = 'joint' if primary == 'target' else 'target'
    policy = actor(primary)
    rows = []
    require(saved is None or len(saved) == len(tasks), 'fork count')
    for i, (truth, (_, name, _)) in enumerate(tasks):
        policy.begin(name)
        games = [g for g in log['games'] if g['idx'] == i and not g['review']]
        require(len(games) == 2, 'missing lecture')
        taught = 0
        for game in games:
            for index, event in enumerate(game['events']):
                public = np.asarray(event['x'])
                pts = event['points']
                ij, action, buy, _ = policy.choose(public, pts)
                require((ij, action, buy) == (event['ij'], event['act'], event['buy']), 'factual move')
                if not buy:
                    continue
                if taught == 1:
                    require(index == 1 and game is games[0], 'second question timing')
                    # Fork the one-step learner before the second answer becomes available.
                    fork = actor(other)
                    fork.begin(name)
                    fork.post = policy.post.copy()
                    fork.cards = [policy.cards[0].copy()]
                    fork.count = 1
                    alt, act, ask, _ = fork.choose(public, pts)
                    require(ask, 'unpaid intervention')
                    same = alt == ij
                    pair = [pts[k] for k in alt]
                    history = game['history'][:run.ref.env.TIMES[index]]
                    board = run.ref.env.restore(history)
                    board.play(pair[act])
                    before = policy.post.copy()
                    if same:
                        require(action == act, 'same question, different action')
                        bit = event['bit']
                    elif saved is not None:
                        bit = saved[i]['bit']
                    else:
                        bit = judge(engine, history, truth, pair)
                    calls = 0 if same else 1+int(truth[0] != 0)
                    row = dict(ij=alt, act=act, same=same, bit=bit, calls=calls)
                    if saved is not None:
                        require(row == saved[i], 'invalid intervention')
                    rows.append(row)
                    fork.update(public[alt[1]]-public[alt[0]], bit)
                    np.testing.assert_array_equal(before, policy.post)
                policy.update(public[ij[1]]-public[ij[0]], event['bit'])
                if taught == 1 and observer:
                    observer(i, before, {primary:policy.post.copy(), other:fork.post.copy()})
                taught += 1
        require(taught == log['lessons'][i]['paid'], 'payments')
        np.testing.assert_allclose(policy.post, log['lessons'][i]['post'], atol=1.e-10, rtol=0.)
        policy.seal()
    return rows


def sources(seed: int, mode: str) -> dict:
    return {p.name:digest(p) for p in (Path(__file__), Path('analysis/quay44_fork_plan.md'),
                                      run.DIR/f'{seed}_{mode}.json')}


def load(seed: int, mode: str) -> list:
    obj = json.loads((DIR/f'{seed}_{mode}.json').read_bytes())
    require(obj['sources'] == sources(seed, mode), 'fork identity')
    return obj['rows']


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait', type=int, default=0)
    cli.add_argument('--replay', action='store_true')
    args = cli.parse_args()
    deadline = time.monotonic()+args.wait
    keys = run.sources()
    DIR.mkdir(exist_ok=True)
    for seed in run.SEEDS:
        for mode in MODES:
            while not (run.DIR/f'{seed}_{mode}.json').exists():
                if time.monotonic() >= deadline:
                    raise FileNotFoundError((seed, mode))
                time.sleep(4)
            path = DIR/f'{seed}_{mode}.json'
            recorded = load(seed, mode) if path.exists() or args.replay else None
            entry = run.load(seed, mode, keys)
            tasks = run.tasks(seed, mode.endswith('_shift'))
            contract = sources(seed, mode)
            with (nullcontext() if recorded else run.ref.env.SayuriGTPClient(
                    *run.ref.env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)) as teacher:
                rows = intervention(entry, tasks, mode, teacher, recorded)
            if not recorded:
                require(contract == sources(seed, mode) and run.sources() == keys, 'source changed')
                with path.with_suffix('.partial').open('x') as f:
                    json.dump(dict(sources=contract,rows=rows), f, allow_nan=False)
                path.with_suffix('.partial').rename(path)
        print(seed, flush=True)


if __name__ == '__main__':
    main()
