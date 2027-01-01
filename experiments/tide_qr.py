"""Replay actual lessons with a numerically stable protected projection and identical row requests."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from experiments import tide_online as m, tide_replay as audit
from mqr.studies import tide_checkpoint
from mqr.studies.tide_student import Learner


def extract(row: dict) -> dict:
    return {k:row[k] for k in ('paid','qualified','score','step','code','proposal','reasons','drift')}


def check_votes(row: dict, reference: dict) -> None:
    for k in ('monitor','train','paid','proposal','n80'):
        if row[k] != reference[k]:
            raise ArithmeticError('Comparison changed '+k)
    for a,b in zip(row['trace'],reference['trace'],strict=True):
        if any(a[k] != b[k] for k in ('code','rows','actions','second','verdict')):
            raise ArithmeticError('Selection or action changed')
    if reference['code'] and row['code'] != reference['code']:
        raise ArithmeticError('Lost an old program')


def study(seed: int) -> dict:
    event, forms, bank, _, native = audit.assets()
    parent, root = m.previous(seed,event)
    ids, rules, perms = m.course(seed)
    prompts = [(m.TRIPLES[k], k, [(m.lang.bodies(f,*m.TRIPLES[k]),q)
                for f,q in zip(m.lang.FAMILIES,bank[m.TRIPLES[k]])]) for k in ids]
    samples, process, final, _, layouts = m.material(seed,parent,forms,event,rules)
    original = json.loads((m.DATA/f'tide_{seed}.json').read_bytes())
    if original['layouts'] != layouts or original['parent'] != root:
        raise ArithmeticError('Different old student or material')
    baseline = original['streams']['active']['rows'].copy()
    out = dict(seed=seed, root=root, runs={})
    for solver,start in [('original',64), ('qr',0), ('resume',32)]:
        if start:
            path = m.DATA/f'tide_{seed}_{start}.e12'
            s, receipts = tide_checkpoint.load(path.read_bytes(),parent,root)
        else:
            s, receipts = Learner(parent,'active'), []
        if solver != 'original':
            s.enable_qr()
        rows = [extract(r) for r in baseline[:start]]
        begin = perf_counter()
        for t in range(start,80):
            result = audit.run_one(s,t,samples[t],prompts[t],process,final,perms[t],native,receipts)
            if solver == 'original':
                baseline.append(result)
            else:
                check_votes(result,baseline[t])
            rows.append(extract(result))
            if t % 8 == 7:
                m.check_all(s,prompts[:t+1])
        if sum(row['paid'] for row in rows) != s.paid:
            raise ArithmeticError('Charge mismatch')
        report = dict(rows=rows, seconds=perf_counter()-begin, released=len(s.index), drift=s.check())
        if seed == 13301 and solver != 'original':
            blob = tide_checkpoint.dump(s,root,receipts)
            dest = m.DATA/f'tide_{seed}_{solver}_80.e12'
            if dest.exists():
                if dest.read_bytes() != blob:
                    raise ArithmeticError('Save conflict')
            else:
                tide_checkpoint.write(dest,blob)
            report['checkpoint'] = m.digest(blob)
        out['runs'][solver] = report
    print(seed, [d['released'] for d in out['runs'].values()], flush=True)
    return out


def totals(raw: list) -> dict:
    out = {}
    for k in ('original', 'qr', 'resume'):
        for first,last in ((0,64),(64,80)):
            rows = [r for obj in raw for r in obj['runs'][k]['rows'][first:last]]
            out[f'{k}_{last}'] = dict(paid=sum(r['paid'] for r in rows),
                qualified=sum(r['qualified'] for r in rows), released=sum(bool(r['code']) for r in rows),
                blocked=sum('protection' in r['reasons'] for r in rows),
                max_drift=max(r['drift'] for r in rows), max_step=max(r['step'] for r in rows))
    return out


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(study,range(13301,13333)))
    report = dict(script=m.digest(Path(__file__).read_bytes()), totals=totals(rows), students=rows)
    (m.ROOT/'analysis/results/tide_qr.json').write_text(json.dumps(report,separators=(',',':'),allow_nan=False))
    print(report['totals'])
