"""Exercise the JSON protocol on fresh boards. The evaluator alone knows the hidden rules."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from experiments.stride_arena import draw
from experiments.stride_coach import Live
from experiments.stride_online import DATA, PAIRS, ROOT, curriculum, digest, inputs, labels
from mqr.studies.compose_student import sign
from mqr.studies.stride_language import bodies

SEED = 11301
BASE = 197810000


def check(live: Live, ids: list, rules: list, panel: list, forms: str) -> dict:
    report = {}
    for i in ids:
        report[i] = {}
        for f in forms:
            count = np.zeros(4, dtype=int)
            outputs = []
            for ep in panel:
                live.handle(dict(op='observe', histories=ep.moves.tolist()))
                result = live.handle(dict(op='ask', question=bodies(f, *PAIRS[i])))
                y = labels(ep.truth, rules[i], 0)
                truth = np.where(y > 0, live.ids[0], live.ids[1])
                a = np.where(np.asarray(result['answer']) == 'A', 1, -1)
                outputs.append(np.array([a, result['top_token'], result['rendered']], dtype='<i8'))
                count += [len(a), (a == y).sum(), (result['top_token'] == truth).sum(),
                          (result['rendered'] == truth).sum()]
            report[i][f] = count.tolist()
            report[i][f+'_digest'] = digest(np.stack(outputs).tobytes())
    return report


def study(dest: Path) -> dict:
    start = perf_counter()
    path = DATA/f'stride_{SEED}_qwen_32.e11'
    live = Live(SEED-2000, path, dest/'mid.e11', 'cuda', calibrate=True)
    initial = live.handle(dict(op='status'))
    _, rules, groups, orders = curriculum(SEED)
    old = [i for g in groups[:4] for i in g if rules[i][2]]
    ids = groups[4]
    panel = [draw(BASE+900+k, 24) for k in range(4)]
    before = check(live, ids, rules, panel, 'H')
    old_before = check(live, old, rules, panel[:1], 'H')
    history = []
    forms = inputs()[1]
    t = perf_counter()
    for j, wave in enumerate(orders[4]):
        for i in wave:
            ep = draw(BASE+12*i+j, (j % 6)*2)
            moves = ep.moves.tolist()
            live.handle(dict(op='observe', histories=moves, teach=True))
            res = live.handle(dict(op='ask', question=bodies('TP'[int(j >= 8)], *PAIRS[i])))
            action = np.where(np.asarray(res['answer']) == 'A', 1, -1)
            ep.play(action)
            branch, reply = ep.reply()
            frame = live.coach.encoder.encode(np.column_stack([ep.moves, reply]))
            book = live.parent.source.book
            follow = np.stack([sign(book.score(frame.base, forms[0][2*((i+j) % 2)+k]))
                               for k in (0, 1)], axis=1)
            ep.finish(follow[np.arange(32), branch])
            mask = np.isin(np.arange(32), res['requested'])
            truth = labels(ep.truth, rules[i], 0)
            verdict = ep.feedback(truth, mask)
            row = live.handle(dict(op='feedback', commitment=res['commitment'], correct=verdict))
            if row['window'] != j+1 or row['paid'] != ep.paid or ep.complete != 32:
                raise ArithmeticError('Lost a payment or failed to terminate')
            history.append(dict(pair=i, requested=res['requested'], right=verdict, paid=ep.paid,
                                hit=int((action == truth).sum()), **{'response': row}))
        if j == 3:
            mid = live.handle(dict(op='publish'))
            live.resume(dest/'mid.e11', dest/'final.e11')
            resumed = live.handle(dict(op='status'))
            if mid['in_progress'] != 8 or resumed != dict(mid, saved=None):
                raise ArithmeticError('Lost progress after reload')
    final = live.handle(dict(op='publish'))
    elapsed = perf_counter()-t
    live.resume(dest/'final.e11', dest/'unused.e11')
    guarded = live.handle(dict(op='verify',
        witnesses=[draw(BASE+700+k, 0).moves.tolist() for k in range(4)],
        checks=[draw(BASE+710+k, 12).moves.tolist() for k in range(4)]))
    old_after = check(live, old, rules, panel[:1], 'H')
    after = check(live, ids, rules, panel, 'TPH')
    if old_before != old_after or sum(x['paid'] for x in history) != final['paid']-initial['paid']:
        raise ArithmeticError('Unexpected old score change or missing charge')
    return dict(seed=SEED, source=digest(path.read_bytes()), initial=initial, mid=mid, resumed=resumed,
                final=final, guarded=guarded, online=history, paid=final['paid']-initial['paid'],
                columns=['rows', 'binary', 'raw_top', 'rendered_top'], rows=len(history)*32,
                before=before, after=after, old_before=old_before, old_after=old_after,
                online_seconds=elapsed, seconds=perf_counter()-start)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    with TemporaryDirectory() as tmp:
        report = study(Path(tmp))
    (ROOT/'analysis/results/stride_live.json').write_text(json.dumps(report, allow_nan=False, indent=1))
    print(report['initial'], report['final'], report['guarded'])
    print(report['paid'], report['after'])
