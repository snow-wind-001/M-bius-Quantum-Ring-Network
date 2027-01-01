"""E9 protocol with early cross-checks. Verify and summarize the second cohort."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .weave_summary import ROOT, OUT, interval, unpack, lesson
else:
    from weave_summary import ROOT, OUT, interval, unpack, lesson

PHASES = {'first':slice(12), 'new':slice(12,20), 'return_A':slice(20,28),
          'return_B':slice(28,32), 'return':slice(20,32), 'all':slice(None)}
POLICIES = ('cover','reuse','discard','banks')


def verify(data: dict, run: dict) -> tuple[dict,np.ndarray]:
    totals = Counter()
    tables = np.array(data['tables'])
    if (len(tables)!=32 or np.any(tables.sum(1)) or
            len(np.unique(tables*tables[:,:1],axis=0))!=32):
        raise ValueError('Unbalanced or duplicated table')
    checks = {}
    rows = []
    def phase(i):
        return int(12<=i<20 or i>=28)
    for i, log in enumerate(run['lessons']):
        d, traces = log['decision'], log['trace']
        if len(traces)!=6 or d['hits'] != traces[5]['hits'] or d['paid'] != sum(r['n'] for r in traces):
            raise ValueError('Settlement failed')
        totals['lessons']+=1
        totals['windows']+=6
        totals['paid']+=d['paid']
        totals['two_actions']+=96
        totals[d['operation']]+=1
        if d['operation']=='wake':
            totals['same_relation_wake']+=int(phase(i)==checks[d['destination']])
            if d['probes'][d['origin']]['hits']>=d['probes'][d['destination']]['hits']:
                raise ValueError('Failed to beat the currently selected bank')
        checks[d['destination']] = phase(i)
        n = np.zeros(16,int)
        votes = np.zeros_like(n)
        y = tables[i]
        old = None
        for j,t in enumerate(traces):
            obs = np.array(data['prefixes'][i][j])[:,:2]
            true = np.c_[obs>=50,obs%10>=5].astype(int) @ [8,4,2,1]
            a, ids, r = np.array(t['a']), np.array(t['pred']), np.array(t['y'])
            paid = r!=0
            if (paid.sum()!=t['n'] or not np.array_equal(y[true[paid]],r[paid]) or
                    not np.all((a==-1)==np.array(t['branch'])) or t['done']!=16 or
                    np.sum(a==r)!=t['hits'] or t['n']> (4 if j<4 else 8)):
                raise ValueError('Bad verdict')
            if j==3:
                if t['n']!=4 or d['probes'][d['origin']]['actions']!=a[paid].tolist():
                    raise ValueError('Probe action changed')
                for probe in d['probes']:
                    if np.sum(r[paid]==probe['actions'])!=probe['hits']:
                        raise ValueError('Counterfactual probe mismatch')
            if j==5:
                if (t['n']!=8 or old!=t['output'] or d['table']!=old
                        or int((n.sum()-votes @ log['fit'])//2)!=d['errors']):
                    raise ValueError('Validation changed the candidate')
                publish = d['hits']>=7 and 8*d['errors']<=n.sum()
                if publish!=(d['action']=='add'):
                    raise ValueError('Unexpected publication')
            n+=np.bincount(ids[paid],minlength=16)
            votes+=np.bincount(ids,weights=r,minlength=16).astype(int)
            old=t['output']
        if not np.array_equal(np.sign(votes),d['witness']):
            raise ValueError('Bad credit history')
        if d['action']=='add':
            for j in range(2):
                signed=np.where(np.array(old)[data['final_pred']]+data['bias'][i][j]>=0,1,-1)
                if not np.array_equal(signed,unpack(log['end'][j])):
                    raise ValueError('Old admitted label changed')
            totals['accepted']+=1
        rows.append((d['alarm'],d['operation']=='wake',d['banks'],len(d['probes']),traces[4]['n']))
    if totals['paid']!=run['cost']['paid']:
        raise ArithmeticError('Unsettled transfer')
    return dict(totals), np.array(rows)


def summarize(data: list) -> dict:
    if [r['seed'] for r in data]!=list(range(9301,9333)):
        raise ValueError('Unexpected students')
    raw, extra, totals = {}, {}, {}
    for a, mode in enumerate(POLICIES):
        metrics, resources, counts = [], [], Counter()
        for record in data:
            r = record['results'][a]
            if r['mode']!=mode:
                raise ValueError('Unexpected order')
            verified, rows = verify(record,r)
            counts.update(verified)
            # Use E9 per-lesson scoring but with the changed assessment schedule.
            tables = np.array(record['tables'])
            seq = [lesson(x, y[record['process']], y[record['final']], record['process_pred'], orig)
                   for x,y,orig in zip(r['lessons'],tables,record['original'],strict=True)]
            scores = {k:np.array([s[k] for s in seq],dtype=float) for k in seq[0]}
            scores.update(dict(zip(('alarm','wake','banks','trials','supplement'),rows.T)))
            t = [x['trace'] for x in r['lessons']]
            obs=np.array(record['prefixes'])[:,:,:,:2]
            ids=np.concatenate([obs>=50,obs%10>=5],axis=3).astype(int)
            true=ids @ [8,4,2,1]
            aa,bb,axis,branch = [np.array([[w[k] for w in steps] for steps in t])
                                  for k in ('a','b','axis','branch')]
            ok = aa==tables[np.arange(32)[:,None,None],true]
            bc = np.take_along_axis(ids,(2*axis[:,:,None]+branch)[...,None],-1)[...,0]
            scores.update(online=ok.mean((1,2)),both=(ok & (bb==2*bc-1)).mean((1,2)))
            metrics.append(scores)
            resources.append(dict(**r['cost'],seconds=r['seconds'],prefix=record['base_paid'],
                                  total=record['base_paid']+r['cost']['paid']))
        raw[mode] = {p:{k:np.array([z[k][sl].mean() for z in metrics]) for k in metrics[0]}
                     for p,sl in PHASES.items()}
        for p,sl in PHASES.items():
            raw[mode][p]['held']=np.array([int(z['qualified'][sl].all()) for z in metrics])
        extra[mode] = {k:float(np.mean([z[k] for z in resources])) for k in resources[0]}
        totals[mode] = dict(counts)
    means = {a:{p:{k:v.mean() for k,v in items.items()} for p,items in m.items()} for a,m in raw.items()}
    ids = np.random.default_rng(9381).integers(32,size=(10000,32))
    pairs = {}
    for a,b in [('banks','cover'),('banks','reuse'),('banks','discard'),('discard','cover'),('reuse','cover')]:
        pairs[a+'-'+b]={p:{k:interval(v-raw[b][p][k],ids) for k,v in vs.items()} for p,vs in raw[a].items()}
    return dict(means=means, costs=extra, totals=totals, minus=pairs)


if __name__=='__main__':
    gz = OUT/'weave_switch.json.gz'
    dest = OUT/'weave_switch.json'
    if '--verify' in sys.argv:
        raw = gz.read_bytes()
        data = json.loads(gzip.decompress(raw))
    else:
        data = [json.loads((ROOT/'.external'/f'weave_switch_{s}.json').read_text()) for s in range(9301,9333)]
        raw = gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    report = summarize(data)
    report['sha256']=hashlib.sha256(raw).hexdigest()
    if '--verify' in sys.argv:
        if report!=json.loads(dest.read_text()):
            raise ValueError('Summary drift')
    else:
        gz.write_bytes(raw)
        dest.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    for a,v in report['means'].items():
        print(a,*(round(v['all'][k],5) for k in ('paid','qualified','end','both','held')))
