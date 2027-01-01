"""Reconstruct the trained student from raw action receipts and inject the actual live state."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from analysis.tidal_score import prompts
from experiments.tidal_encode import Internal, CACHE
from experiments.tidal_study import FILE, load, prefix, pair, menu, schedule, random
from mqr.studies.tidal_loop import VECTORS, ROT, Revision, encode
from mqr.studies.tidal_words import OUT, ROOT, BLIND, WORDS


def reconstruct(source: dict, pupil: Revision, seed: int) -> None:
    """Ignore teacher opcodes and middle or final answer fields when replaying the student."""
    assert source.get('seed', seed) == seed
    public = [[(s, m) for s, m, _ in rows] for rows, _ in schedule(seed)]
    assert len(public) == len(source['stages']) == 8
    for j, (step, course) in enumerate(zip(source['stages'], public)):
        r = random.Random(seed*100+j)
        b = prefix(r)
        assert b.move_history == step['prefix']
        for (start, seq), record in zip(course, step['issued'], strict=True):
            options, votes, _ = pair(b, r)
            action, trace = pupil.predict(start, seq, votes)
            assert [*options, action] == record[:3]
            b.play(options[action])
            reply = menu(b, r, 1)[0]
            assert reply == record[3]
            b.play(reply)
            pupil.result(bool(record[4]))
        b.play(100)
        b.play(100)
        assert b.game_over
        pupil.update()
        assert np.array_equal(pupil.scores > 1.e-9, step['table'])


def trained() -> Revision:
    s = Revision(load()['inject'])
    reconstruct(json.loads(FILE.read_bytes())['arms']['inject'][0], s, 30001)
    assert len(s.known) == 128 and not s.buffer
    return s


def main() -> None:
    t = perf_counter()
    torch.set_num_threads(1)
    s = trained()
    net = Internal()
    n = len(WORDS)
    with np.load(CACHE, allow_pickle=False) as data:
        center = data['neutral'][n:, 0].astype(float).mean(0)
        shift = (data['inject'][n:].astype(float)-data['neutral'][n:].astype(float)).mean(0)
    pairs = []
    for depth in (8, 32):
        start, q, ans = prompts(BLIND, depth, True, 30120+depth)
        for k in range(2):
            for initial in (0, 1):
                h = VECTORS[initial]
                trace = []
                for i in q[k]:
                    color = int((VECTORS @ h).argmax())
                    ux = net.run([WORDS[i]], [color], 'inject')[0][0]
                    u0 = net.run([WORDS[i]], [color], 'neutral')[0][0]
                    live = float(encode(u0.astype(float), ux.astype(float), center, shift[color]) @ s.w)
                    stored = float(s.scores[i, color])
                    assert (stored > 1.e-9) == (live > 1.e-9)
                    after = int(live>1.e-9)
                    h = ROT[after-color] @ h
                    trace.append([int(i), color, live, stored, after])
                pairs.append(dict(initial=initial, depth=depth, end=after, correct=after==int(ans[k, initial]), trace=trace))
    rows = [j for p in pairs for j in p['trace']]
    out = dict(data=pairs, n=len(rows), tokens=net.tokens, error=max(abs(j[2]-j[3]) for j in rows),
               seconds=perf_counter()-t, peak=torch.cuda.max_memory_allocated(),
               source=sha256(Path(__file__).read_bytes()).hexdigest(), receipts=sha256(FILE.read_bytes()).hexdigest())
    f = OUT/'tidal_trace.json'
    if not f.exists():
        f.write_text(json.dumps(out, allow_nan=False)+'\n')
    else:
        expected = json.loads(f.read_bytes())
        assert out['source'] == expected['source'] and all(
            a[-1] == b[-1] for a, b in zip(rows, [r for p in expected['data'] for r in p['trace']], strict=True))
    print({k: v for k, v in out.items() if k != 'data'})


if __name__ == '__main__':
    main()
