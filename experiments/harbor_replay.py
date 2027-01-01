"""Rebuild E13 prefixes from real E12 parents and compare two existing logs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from types import SimpleNamespace

import numpy as np

from experiments import harbor_online as m
from mqr.studies.harbor_checkpoint import dump, load, write
from mqr.studies.harbor_rule import rotation
from mqr.studies.harbor_student import verify
from mqr.studies.harbor_turn import Adaptive


def _check(ok: bool, what: str) -> None:
    if not ok:
        raise ArithmeticError(what)


def replay(seed: int) -> dict:
    """Test 64 lessons only. A published archive is compared byte for byte, never replaced."""
    main = (m.DATA/f'harbor_{seed}.json').read_bytes()
    rank = (m.DATA/f'harbor_rank_{seed}.json').read_bytes()
    ref, trace = json.loads(main), json.loads(rank)
    parent, ctx, old, meta = m.setup(seed)
    _check(all(ref[k] == meta[k] for k in ('seed','layouts','parent','ids','programs','plan'))
           and trace['seed'] == seed and trace['log'] == m.digest(main), 'source mismatch')
    rows = trace['runs']['early_quarter']['rows'][:64]
    baseline = ref['streams']['early']['rows']
    _check(len(rows) == len(baseline) == 64, 'truncated study')
    bank = m.legacy(parent)
    before = m.old_scores(parent, old, bank)
    s = Adaptive(parent, 'early', 'quarter')
    exam, ids, prompts = ctx[2], ctx[3], ctx[5]
    frame = SimpleNamespace(bits=exam[0])
    receipts, committed, old_checks, changed = [], [], 0, 0
    for t, (record, plain) in enumerate(zip(rows, baseline, strict=True)):
        row = m.run(s, t, ctx, receipts)
        d = row['trace'][-1]['decision']
        for k in row.keys()-{'forced','native','trace'}:
            _check(row[k] == record[k], f'{seed}/{t} rank {k}')
        _check(d['failed'] == record['failed'] and d['chart'] == record['chart'],
               'coordinate history')
        for a, b in zip(row['trace'], plain['trace'], strict=True):
            _check(all(a[k] == b[k] for k in a.keys()-{'decision'}), 'interaction changed')
        _check(plain['paid'] == d['paid'] == sum(len(x['correct']) for x in receipts[-12:]),
               'charge mismatch')
        key = m.TRIPLES[ids[t]]
        outputs = []
        for text, q in prompts[key][:2]:
            scores = s.answer(frame, text, q)
            _check(np.array_equal(scores, q.bias+rotation(exam[0], d['code'])), 'publication')
            outputs.append(scores)
        committed.append(outputs)
        if (t+1) % 8 == 0:
            verify(s)
            changed += int(np.count_nonzero(m.old_scores(s.previous(), old, bank) != before))
            old_checks += before.size
    blob = dump(s, meta['parent'], receipts)
    restored, records = load(blob, parent, meta['parent'])
    _check(receipts == records and restored.paid == sum(r['paid'] for r in rows), 'history')
    changed += int(np.count_nonzero(m.old_scores(restored.previous(), old, bank) != before))
    old_checks += before.size
    _check(changed == 0, 'legacy score drift')
    bound_checks, new_changed = 0, 0
    for t, record in enumerate(rows):
        key = m.TRIPLES[ids[t]]
        code = record['proposal'] if record['released'] else 0
        for (text, q), original in zip(prompts[key][:2], committed[t], strict=True):
            observed = restored.read(key, q)
            _check(observed == code, 'binding changed')
            new_changed += int(np.count_nonzero(original != restored.answer(frame, text, q)))
            bound_checks += len(exam[0])
    _check(new_changed == 0, 'council action drift')
    file = m.DATA/f'harbor_{seed}_64.e13'
    if not file.exists():
        write(file, blob)
    _check(not file.is_symlink() and file.read_bytes() == blob, 'archive mismatch')
    out = dict(seed=seed, sha256=m.digest(blob), parent=meta['parent'], main=m.digest(main),
               rank=m.digest(rank), bytes=len(blob), lessons=len(rows), windows=len(receipts),
               actions_per_turn=32*len(receipts), legacy_checks=old_checks, legacy_changed=changed,
               bound_checks=bound_checks, bound_changed=new_changed, paid=s.paid,
               teach=sum(r['teach'] for r in rows), monitor=sum(r['monitor'] for r in rows),
               qualified=sum(r['qualified'] for r in rows), released=len(s.index),
               plain_qualified=sum(r['qualified'] for r in baseline),
               gained=sum(r['qualified'] and not b['qualified'] for r,b in zip(rows, baseline)),
               lost=sum(b['qualified'] and not r['qualified'] for r,b in zip(rows, baseline)),
               wrong=sum(r['wrong'] for r in rows), failures=sum(len(r['failed']) for r in rows),
               rescued=sum(bool(r['failed']) and r['released'] for r in rows),
               rescued_qualified=sum(bool(r['failed']) and r['qualified'] for r in rows),
               rotated_qualified=sum(r['chart'] == 1 and r['qualified'] for r in rows),
               rotated=sum(c == 1 for c in s.choices.values()), drift=s.check())
    print(seed, out['sha256'][:10], out['paid'], flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4, choices=range(1,6))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        students = list(pool.map(replay, m.SEEDS))
    keys = set(students[0])-{'seed','sha256','parent','main','rank','drift'}
    totals = {k:sum(x[k] for x in students) for k in sorted(keys)}
    result = dict(prefix=64, mode='early', route='quarter', count=len(students),
                  max_final_drift=max(x['drift'] for x in students), totals=totals, students=students)
    output = m.ROOT/'analysis/results/harbor_replay.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(totals)


if __name__ == '__main__':
    main()
