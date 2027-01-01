"""Replay one student's four games through actual selected Qwen layers, independently of the stored predictions."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from experiments.lagoon_loop_three import Language, controls, OUT as SOURCE
from experiments.lagoon_loop_go import OUT as GAMES, region
from mqr.studies.lagoon_loop_game import Student, Ring

OUT = GAMES.with_name('lagoon_loop_trace.json')


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.8)
    start = perf_counter()
    model = Language()
    student = Student()
    scenes = json.loads(SOURCE.read_text())['scenes']
    games = json.loads(GAMES.read_text())['runs']['live']['students'][0]
    ready = perf_counter()
    log = []
    for episode in games['episodes']:
        ring = Ring()
        for point in episode['moves'][:8:2]:
            ring.push(region(point))
        for j, previous in enumerate(episode['records']):
            x = ring.read()
            row = int(x[3])
            choices = []
            for h in range(2):
                scene = scenes[2 * previous['scene'] + h]
                seg, _ = model.prepare([(scene['new'], scene['old'])])
                y = model.run(seg, controls(torch.tensor([[row]], device='cuda')))[0].cpu().numpy()
                predicted = int((y[1] - y[0]).argmax())
                old = np.asarray(scene['active'])[[0, row + 1]]
                choices.append(dict(row=row, output=predicted, error=float(abs(y - old).max())))
                row = int(x[predicted])
                del seg
            act = student.propose(predicted)
            if (
                x.tolist() != previous['x']
                or choices[0]['output'] != previous['selected']
                or predicted != previous['guess']
                or act != previous['action']
                or previous['options'][act] != episode['moves'][8 + 2 * j]
            ):
                raise ValueError('Unrolled and table decisions differ')
            ring.push(act)
            student.settle(previous['verdict'])
            log.append(choices)
    result = dict(
        source=sha256(GAMES.read_bytes()).hexdigest(),
        seed=games['seed'],
        log=log,
        max_error=max(s['error'] for r in log for s in r),
        cost=model.cost,
        seconds=perf_counter() - ready,
        init=ready - start,
    )
    OUT.write_text(json.dumps(result, allow_nan=False, indent=1) + '\n')
    print(result['seconds'], result['max_error'], result['cost'])


if __name__ == '__main__':
    main()
