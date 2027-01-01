"""E36C scripted run through the exact two-student teaching interface, without private files."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

from experiments import cove_shift as b, cove_live as live
from mqr.go import GoBoard

PATH = b.c.go.OUT / 'cove_sessions'
SEEDS = tuple(range(36301, 36309))


def inputs() -> dict:
    files = ('experiments/cove_session.py','analysis/cove_live_plan.md','experiments/cove_live.py',
             'experiments/pier_live.py','mqr/studies/pier_live.py','experiments/prism_classroom.py',
             'mqr/studies/cove_query.py')
    return {**b.inputs(), **{p: sha256((b.c.ROOT / p).read_bytes()).hexdigest() for p in files}}


def play(seed: int, source, records=None) -> list:
    env = live.Course(seed, 32)
    tasks, _ = b.schedule(seed, 'shift')
    events = []

    def send(op, **data):
        event = dict(op=op, **data)
        if records is not None:
            original = records[len(events)]
            assert all(original[k] == v for k, v in event.items())
            event = original
        env.apply(event, source)
        events.append({k:v for k,v in event.items() if not k.endswith('_ns')})

    def answer():
        q = env.question
        board = GoBoard(10)
        for p in q['history']:
            board.play(p)
        assert board.board == q['board']
        send('mark', correct=b.c.label(board, q['probe'], truth))

    for key, truth in tasks:
        send('begin', text=list(key))
        for _ in range(32):
            send('ask')
            if env.question:
                answer()
        send('seal')
        for _ in range(env.tests):
            send('test')
            answer()
        send('finish')
    assert env.closed == 18 and (source is None or source.encoder is None)
    return events


def collect(seed: int) -> int:
    lock = inputs()
    source = live.Source('cpu')
    try:
        events = play(seed, source)
    finally:
        source.close()
    assert lock == inputs()
    with (PATH / f'{seed}.json').open('x') as f:
        json.dump(dict(inputs=lock, events=events, seed=seed), f, separators=(',',':'), ensure_ascii=False)
    return seed


def main() -> None:
    PATH.mkdir(exist_ok=True)
    lock = inputs()
    pending = []
    for seed in SEEDS:
        path = PATH/f'{seed}.json'
        if path.exists():
            assert json.loads(path.read_bytes())['inputs'] == lock
        else:
            pending.append(seed)
    with ProcessPoolExecutor(3) as pool:
        for seed in pool.map(collect, pending):
            print(seed, flush=True)


if __name__ == '__main__':
    main()
