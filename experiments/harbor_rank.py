"""Trace-aligned post hoc E13 tests of a second coordinate system at constant width."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np

from experiments import harbor_online as m
from mqr.studies.harbor_student import verify
from mqr.studies.harbor_turn import Adaptive, ROUTES
from mqr.studies.harbor_rule import rotation

PLAN = m.ROOT/'analysis/harbor_rank_plan.md'


def compare(row: dict, ref: dict, unchanged: bool) -> None:
    for field in ('paid','teach','monitor','proposal','n80','online','identified'):
        if row[field] != ref[field]:
            raise ArithmeticError(field)
    for a,b in zip(row['trace'],ref['trace'],strict=True):
        if any(a[k] != b[k] for k in ('issued','second','ids','verdict','code')):
            raise ArithmeticError('Intervention changed an interaction')
    if unchanged:
        for field in ('qualified','score','reasons','step','drift','native'):
            if row[field] != ref[field]:
                raise ArithmeticError('Reproduction failed '+field)


def compact(row: dict) -> dict:
    out = {key:val for key,val in row.items() if key not in ('trace','native','forced')}
    d = row['trace'][-1]['decision']
    out.update(failed=d['failed'], chart=d['chart'])
    return out


def rank_info(c: np.ndarray, prompts: dict, order: list) -> dict:
    x = np.vstack([c]+[np.r_[1.,q.cue] for i in order for _,q in prompts[m.TRIPLES[i]][:2]])
    return dict(rows=len(x),rank=int(np.linalg.matrix_rank(x)),
                lexical=int(np.linalg.matrix_rank(x[:,1:257])),
                middle=int(np.linalg.matrix_rank(x[:,257:])))


def study(seed: int) -> None:
    old_log = (m.DATA/f'harbor_{seed}.json').read_bytes()
    ref = json.loads(old_log)
    start = perf_counter()
    parent, ctx, frame, info = m.setup(seed)
    if any(info[k]!=ref[k] for k in ('parent','layouts','ids','programs','plan')):
        raise ArithmeticError('Source changed')
    bank = m.legacy(parent)
    before = m.old_scores(parent,frame,bank)
    _, _, exam, ids, programs, prompts, _ = ctx
    out = dict(seed=seed, log=m.digest(old_log), plan=m.digest(PLAN.read_bytes()),
               parent_keys=len(parent.c), rank=rank_info(parent.c,prompts,ids), runs={})
    baseline = ref['streams']['early']['rows'].copy()
    for mode,route in [('early',r) for r in ROUTES]+[(r,'quarter') for r in ('early_reset','probe','inspect')]:
        s = Adaptive(parent,mode,route)
        reference = baseline if mode=='early' else ref['streams'][mode]['rows']
        rows = []
        begin = perf_counter()
        for t in range(80 if mode=='early' else 64):
            row = m.run(s,t,ctx)
            if t >= len(reference):
                if route != 'plain':
                    raise ArithmeticError('Missing reference')
                reference.append(row)
            else:
                compare(row, reference[t], route=='plain')
            saved = compact(row)
            sig = saved['failed']
            if sig and sig[0]['singular'][0] < 1.e-10 and sig[0]['error'] > 1.e-6:
                saved['incompatible'] = True
            if mode == 'early':
                code = row['proposal']
                allowed = not ({'monitor','train'} & set(row['reasons']))
                raw = rotation(exam[0], code) if allowed else np.zeros(len(exam[0]))
                saved['lookup'] = bool(allowed and (raw==exam[1][t]).mean()>=.90)
            rows.append(saved)
            if (t+1) % 8 == 0:
                verify(s)
        elapsed = perf_counter()-begin
        changed = int((m.old_scores(s.previous(),frame,bank)!=before).sum())
        if changed or sum(r['paid'] for r in rows)!=s.paid:
            raise ArithmeticError('Drift or payment')
        # Direct raw language feature test. Give the chart as side information if registered.
        for t, row in enumerate(rows):
            key = m.TRIPLES[ids[t]]
            if row['released']:
                query = prompts[key][2][1]
                code = s.raw(query.cue, s.choices[key])
                row['unbound'] = float((rotation(exam[0],code) == exam[1][t]).mean())
                row['unbound_exact'] = bool(code==programs[t])
                if s.read(key,query) != row['proposal']:
                    raise ArithmeticError('Lost a binding')
        out['runs'][mode+'_'+route] = dict(rows=rows, seconds=elapsed, changed=changed,
                 bytes=sum(a.nbytes for a in (s.q,s.w,s.c,s.expected)),old_scores=before.size,
                 rank=int(np.linalg.matrix_rank(s.c)), keys=len(s.c), paid=s.paid)
    out['seconds'] = perf_counter()-start
    (m.DATA/f'harbor_rank_{seed}.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':')))
    print(seed,round(out['seconds'],2),[sum(r['qualified'] for r in v['rows']) for v in out['runs'].values()],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,choices=range(1,9),default=5)
    p.add_argument('--seed',type=int,choices=m.SEEDS)
    args = p.parse_args()
    if args.seed is not None:
        study(args.seed)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(study,m.SEEDS))
