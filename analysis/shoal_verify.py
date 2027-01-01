"""Recompute fees, forgetting, and paired results from E25 records and hidden panels."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.shoal_study import (ARMS, OUT, SEEDS, create, game, hashes,
                                      matrix, schedule)


def measure(rows: list[dict]) -> dict:
    """Including never solved as 49 and immediate solutions as zero."""
    n = len(rows)
    return dict(fee=sum(x['paid'] for x in rows), paid=sum(x['paid'] for x in rows)/n,
                online=sum(x['hit'] for x in rows)/(48*n),
                first=sum(x['first'] for x in rows)/n, stay=sum(x['stay'] for x in rows)/n,
                initial=sum(x['first']==0 for x in rows)/n,
                final=sum(x['final'] for x in rows)/n, failure=sum(x['first']==49 for x in rows),
                accepted=sum(x['approved'] for x in rows),
                edits=sum(x['edit'] for x in rows),
                turns=sum(x['loss'] for x in rows),
                old=sum(x['retained'] for x in rows)/n)


def student(z: dict) -> dict:
    rows = z['ledger']
    margin = [p for x in rows for p in x['margin']]
    assert len(margin) == 3*len(rows) and len(z['blind']) == 6
    assert z['cost']['paid'] == sum(x['paid'] for x in rows)
    assert z['cost']['action'] == len(rows)*48
    for x in rows:
        curve = x['curve']
        assert set(curve) <= {'0','1'} and len(curve) == x['paid']+1 <= 49
        assert (x['start']==x['target']) == bool(int(curve[0]))
        assert (x['final_q']==x['target']) == bool(x['final'])
        assert x['first'] == (curve.index('1') if '1' in curve else 49)
        assert x['stay'] == (curve.rfind('0')+1 if curve[-1]=='1' and x['final'] else 49)
    out = dict(bytes=z['memory'][-1], seconds=z['elapsed'], path=z['path'],
               wins=sum(p>0 for p in margin), margin=np.mean(margin),
               proposal=z['cost'].get('peak_proposal',0),
               registered_loss=sum(x['approved']*x['loss'] for x in rows),
               wrong_accept=sum(x['approved']*(1-x['final']) for x in rows),
               worst=max(x['loss'] for x in rows))
    novel = [x for x in rows if x['source']==-1]
    switches = [[x for x in novel if x['stage']==i] for i in range(1,6)]
    sets = dict(all=rows, common=[x for x in rows if x['i']>=8], new=novel,
                call=[x for x in rows if x['source']>=0],
                early=[x for x in novel if x['stage']<2], late=[x for x in novel if x['stage']>=4],
                entry=switches[0][:3], return3=sum((g[:3] for g in switches[1:]),[]),
                later=sum((g[3:] for g in switches[1:]),[]))
    sets.update({k:[x for x in rows if x['kind']==k] for k in ('same','change','regular','exception')})
    sets.update({f's{i}':[x for x in novel if x['stage']==i] for i in range(6)})
    for name, group in sets.items():
        out.update({name+'_'+k:v for k,v in measure(group).items()})
    for key in z['blind'][0]:
        begin = int(key=='B')
        panel = np.asarray([h[key] for h in z['blind'][begin:]])=='111'
        rates = panel.mean(axis=1)
        out[key+'_final'] = rates[-1]
        out[key+'_first'] = rates[0]
        out[key+'_F'] = rates[0]-rates.min()
        out[key+'_fall'] = (np.maximum.accumulate(rates)-rates).max()
        out[key+'_lost'] = int((panel[0] & ~panel.all(axis=0)).sum())
        out[key+'_missing'] = int((panel[0] & ~panel[-1]).sum())
        for i,a in enumerate(rates,begin):
            out[key+f'_wave{i}'] = a
    return out


def replay(z: dict) -> int:
    """Replay first student's actions against the independent saved replies."""
    seed = SEEDS[0]
    teacher, held = schedule(seed)
    x = matrix([c.task for c in teacher])
    s = create('edit')
    for i,(c,row) in enumerate(zip(teacher,z['ledger'],strict=True)):
        s.begin(x[i])
        curve, hits = [s.q==c.task.lags], 0
        for g in range(3):
            # Random White shares the menu generator, so consume its random draws too.
            log,h,t = game(s,c.task,seed*500+i*3+g)
            assert row['games'][g] == log
            hits += h
            curve.extend(t)
        s.finish()
        assert hits==row['hit'] and list(s.q)==row['final_q']
        assert ''.join('1' if value else '0' for value in curve)==row['curve']
        for bank in s.channels:
            n = len(bank.labels)
            design = bank.keys @ bank.keys.T + bank.penalty*np.eye(n)
            np.testing.assert_allclose(design@bank.inverse, np.eye(n), atol=1.e-11,rtol=0)
            np.testing.assert_allclose(design@bank.dual, np.eye(8)[bank.labels], atol=1.e-11,rtol=0)
        if i==len(teacher)-1 or c.stage!=teacher[i+1].stage:
            for name,items in held.items():
                parts = s.stored(matrix(items))==np.array([t.lags for t in items])
                assert [''.join('1' if b else '0' for b in r) for r in parts]==z['blind'][c.stage][name]
    return s.meter['action']


def compute(data: dict) -> dict:
    all_rows = data['rows']
    assert data['inputs']==hashes() and list(map(int,all_rows))==list(SEEDS)
    estimates = {k:[] for k in ARMS}
    earlier = []
    eligible = []
    turns = {}
    for key, group in all_rows.items():
        courses, panels = schedule(int(key))
        assert group['edit']['digest']==group['queue']['digest']
        assert group['edit']['blind']==group['queue']['blind']
        for mode,z in group.items():
            estimates[mode].append(student(z))
            for x,c in zip(z['ledger'],courses[8 if mode=='late' else 0:],strict=True):
                assert list(c.task.lags)==x['target'] and c.source==x['source'] and c.kind==x['kind']
            assert all(len(h[k])==len(v) for k,v in panels.items() for h in z['blind'])
        a,b = (group[k]['ledger'] for k in ('edit','cold'))
        earlier.append(sum(x['paid'] for x in a[:8]))
        for x,y in zip(a,b,strict=True):
            if x['source']==-1 and x['first']<49 and 0<y['first']<49:
                eligible.append(1.-x['first']/y['first'])
    means = {m:{k:np.mean([s[k] for s in students]) for k in students[0]} for m,students in estimates.items()}
    # One shared bootstrap index matrix for all endpoints.
    n = len(SEEDS)
    idx = np.random.default_rng(17771).integers(n,size=(10000,n))
    weights = np.array([np.bincount(r,minlength=n) for r in idx])/n
    differences = {}
    for arm,vals in estimates.items():
        keys = list(vals[0])
        pairs = list(zip(vals,estimates['edit'],strict=True))
        xy = np.array([[a[k]-b[k] for k in keys] for a,b in pairs])
        lo,hi = np.quantile(weights @ xy, [.025,.975], axis=0)
        differences[arm] = {k:v for k,v in zip(keys,np.stack([xy.mean(0),lo,hi],axis=1).tolist())}
        turns[arm] = dict(save=sum(bool(a['all_fee']>b['all_fee']) for a,b in pairs),
                          both=sum(bool(a['all_fee']>b['all_fee'] and a['new_online']<=b['new_online']
                                       and a['new_final']<=b['new_final']) for a,b in pairs))
    changes = paired([(y['late_paid']-x['late_paid'])-(y['early_paid']-x['early_paid'])
                      for x,y in zip(estimates['edit'],estimates['cold'])])
    cold, ridge, locked = (differences[k] for k in ('cold','ridge','locked'))
    passed = dict(edit=locked['change_final'][2]<0 and locked['same_final'][2]<=.01
                       and means['edit']['worst']<=.01,
                  transfer=cold['all_fee'][1]>0 and changes[1]>0 and cold['all_online'][2]<=.01
                           and cold['all_final'][2]<=.01,
                  ridge=ridge['all_fee'][1]>0 and all(ridge[k][2]<=.01 for k in
                               ('new_online','new_final','new_A_final','B_final')),
                  cross=differences['local']['all_fee'][1]>0,
                  paid_back=differences['late']['all_fee'][1]>0)
    out = dict(means=means, minus_edit=differences, saved=turns,
               checks={k:bool(v) for k,v in passed.items()}, trend=changes,
               eligible=len(eligible), gain=np.mean(eligible), first_cost=paired(earlier),
               replay=replay(all_rows[str(SEEDS[0])]['edit']),
               max_drift=max(g['edit']['drift'] for g in all_rows.values()),
               same_table=sum(r['edit']['digest']==r['table']['digest'] for r in all_rows.values()),
               same_table_blind=sum(r['edit']['blind']==r['table']['blind'] for r in all_rows.values()))
    for m,series in estimates.items():
        items = [x for r in all_rows.values() for x in r[m]['ledger'] if x['source']==-1]
        out.setdefault('by',{})[m] = {k:sum(x['first']<=k for x in items) for k in (0,4,8,16,24,32,48)}
    return out


def main() -> None:
    src = OUT/'shoal_study.json'
    summary = compute(json.loads(src.read_text()))
    summary['data'] = sha256(src.read_bytes()).hexdigest()
    (OUT/'shoal_verify.json').write_text(json.dumps(summary,allow_nan=False,indent=1)+'\n')
    print({k:v for k,v in summary.items() if k not in ('means','minus_edit','saved','by')})


if __name__=='__main__':
    main()
