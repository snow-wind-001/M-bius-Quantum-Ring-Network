"""Replay E14 purchases, conditionally retire per-address teaching state and verify reloads."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing

import numpy as np

from experiments import buoy_role as study
from experiments.buoy_text import ROOT, DATA, SEEDS, registered, bodies
from experiments.buoy_online import restore, inputs, digest, packed
from mqr.studies.buoy_archive import RoleReader, Session, compact, dump, load, save
from mqr.studies.buoy_role import analyze


def pack(seed: int) -> dict:
    reference = json.loads((DATA/f'buoy_role_{seed}.json').read_text())
    paid = reference['runs']['warm']['steps']
    _,train,exam,items,meta = study.setup(seed)
    _,bank,titles,codes,root = restore(seed,inputs()[0])
    if root!=reference['source'] or reference['layouts']!=meta['layouts'] or bank!=registered(seed):
        raise ValueError('Unknown parent')
    original = RoleReader('warm')
    session = Session(original,titles,codes,0)
    rng = np.random.default_rng([seed,19635])
    for i,(q,a,_,ep,follow,y,target,text) in enumerate(train):
        # Deliberately ignore y, target, and unpurchased rewards.
        t = paid[i]
        j,row,phase = original.offer(items[text],a,rng.permutation(32))
        if (row!=t['row'] or phase!=t['phase'] or int(q.indices[j])!=t['choice']
                or packed(a[j])!=t['action'] or (row is None)!=(t['correct'] is None)):
            raise ArithmeticError('Mismatch before purchase')
        if row is not None and original.settle(t['correct'])!=t['event']:
            raise ArithmeticError('Changed decision')
    before = dump(original,root,len(train))
    held, checks = [],[]
    for group in exam.values():
        for q,k,p,y,_,text,_ in group:
            off = analyze(text,np.zeros((len(study.tokenize(text)),5,1024)),
                          session.vocab,session.titles,q.indices)
            held.append((items[text],off))
            checks.append((q,k,p,y,text))
    after = compact(original,held)
    small = dump(after,root,len(train))
    restored,n = load(small,root)
    live = Session(restored,titles,codes,n)
    correct,actions,changed = 0,0,0
    for (x,_),(q,k,p,y,text) in zip(held,checks,strict=True):
        old = int(original.scores(x)[x.row].argmax())
        z,ids,closed = live.describe(text,None)
        new = int(restored.scores(z)[z.row].argmax())
        if not closed or not np.array_equal(ids,q.indices) or old!=new:
            raise ArithmeticError('Unexpected read after compaction')
        correct += int(ids[new]==k)
        changed += int((p[new]!=p[old]).sum())
        actions += int((p[new]==y).sum())
    if changed or correct!=len(held) or n!=112:
        raise ArithmeticError('Reject irreversible change')
    path = DATA/f'buoy_{seed}_112.e14'
    if not path.exists():
        save(path,small,root)
    if path.read_bytes()!=small:
        raise ValueError('Existing archive differs')
    print(seed,len(before),len(small),flush=True)
    return dict(seed=seed,source=root,prior=meta['paid_before'],paid=restored.paid,bytes=len(small),
                before=len(before),raw=digest(before),saved=digest(small),
                held=len(held),correct=correct,actions=actions,changed=changed)


def main() -> None:
    study.FEATURES = study.load_all()
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
        records = list(pool.map(pack,SEEDS))
    totals = {k:sum(r[k] for r in records) for k in ('prior','paid','bytes','before','held','correct','actions','changed')}
    print(totals)
    (ROOT/'analysis/results/buoy_pack.json').write_text(json.dumps(dict(students=records,totals=totals),indent=2))


if __name__=='__main__':
    main()

