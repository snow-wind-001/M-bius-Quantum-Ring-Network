"""E34 cross-check. Independently solve the primary KKT system and verify the bill and timing."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from analysis.harbor_engine_dev import GoBoard, K, field

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'analysis/results'
OUT = BASE/'harbor_engine_check.json'
L,R = np.triu_indices(16,1)
AT = [8,12,16,20,24,32,40,48]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observation(history: list, points: list) -> np.ndarray:
    """Compute [two criteria,16,50] without calling the fitted model or the delay ring."""
    b = GoBoard(10)
    for p in history:
        b.play(p)
    v = []
    for k in (0,2,4):
        for n in (1,2,4,8):
            y = sum(((-1.)**(j+1))*K[k,:,history[-1-j]] for j in range(n))
            v.append(y*.1/np.sqrt(n))
    x = np.column_stack((field(b)[:,:38],np.array(v).T))
    around = np.stack([x[list(b._neighbors(p))].mean(0) for p in points])
    return np.stack((x[points],around))


def entries(games: list):
    for g in games:
        if g['task']==0 or g['review']:
            continue
        for e,t in zip(g['events'],AT,strict=True):
            if not e['buy']:
                continue
            points = [e['pool'][j] for j in e['ix']]
            x = observation(g['history'][:t],points)[g['task']-1]
            q = np.asarray(e['ranks'])
            y = np.sign(q[R]-q[L])
            yield x[R]-x[L],y,e


def refit(paths: dict) -> tuple:
    """Use a dense saddle-point solve and the same three eligible margins."""
    gram = .1*np.eye(50)
    rhs = gram[:,0].copy()
    source = []
    for f,y,e in entries(paths['common']):
        valid = y!=0
        gram += f[valid].T@f[valid]/120
        rhs += y@f/120
        source.append((f[0],y[0]))
    w = np.linalg.solve(gram,rhs)
    eligible = [f for f,z in source if z*(f@w)>0.]
    C = np.stack(sorted(eligible,key=lambda f: abs(f@w))[:3])
    assert len(source)==24 and C.shape==(3,50) and np.linalg.cond(C)<1.e4
    values = C@w
    trajectory = [w]
    drift,discrepancy = 0.,0.
    for f,y,e in entries(paths['active']):
        discrepancy = max(discrepancy,abs(f[0]@w-e['margin']))
        valid = y!=0
        gram += f[valid].T@f[valid]/120
        rhs += y@f/120
        system = np.block([[gram,C.T],[C,np.zeros((3,3))]])
        w = np.linalg.solve(system,np.r_[rhs,values])[:50]
        drift = max(drift,np.max(np.abs(C@w-values)))
        trajectory.append(w)
    assert len(trajectory)==13 and discrepancy<1.e-9 and drift<1.e-9
    return np.stack(trajectory),float(drift),float(discrepancy)


def bill(streams: dict) -> dict:
    totals = Counter()
    for s in streams.values():
        for mode,games in s['paths'].items():
            n = 0
            for g in games:
                assert len(g['events'])==8 and g['history'][-2:]==[100,100]
                totals['games'] += 1
                for e,t in zip(g['events'],AT,strict=True):
                    assert e['pool'][e['pick']]==g['history'][t]
                    assert (e['ranks'] is not None)==(g['review'] or e['buy'])
                    assert len(set(e['ix']))==16 and e['ix'][:2]==[0,1]
                    if e['buy']:
                        n += 1
                        assert len(e['ranks'])==16
                        totals['paid'] += 1
                    else:
                        assert e['step']==0.
                        totals['audit' if g['review'] else 'skipped'] += 1
            assert n=={'common':48,'full':24}.get(mode,12)
    assert dict(totals)==dict(games=600,paid=1296,skipped=2160,audit=1344)
    return dict(totals)


def threshold(rows: list, limit: float) -> dict:
    curves = [r['curve'] for r in rows]
    first = [next((j for j,z in enumerate(v) if z>=limit),25) for v in curves]
    held = [next((j for j in range(len(v)) if min(v[j:])>=limit),25) for v in curves]
    if limit==.8:
        assert first==[r['n80'] for r in rows] and held==[r['stable'] for r in rows]
    return dict(first=first,stable=held,first_n=sum(v<25 for v in first),
                held_n=sum(v<25 for v in held),from_below=sum(x>0 and y<25 for x,y in zip(first,held)),
                first_bill=[v+48 if v<25 else None for v in first],
                stable_bill=[v+48 if v<25 else None for v in held],
                reached_by=[sum(i<=n for i in first) for n in range(len(curves[0]))],
                stable_by=[sum(i<=n for i in held) for n in range(len(curves[0]))])


def compare(a: list, b: list) -> dict:
    assert len(a)==len(b)==12
    usable = [(x,y) for x,y in zip(a,b) if x<25 and 0<y<25]
    return dict(usable=len(usable),both_failed=sum(x==y==25 for x,y in zip(a,b)),
                earlier=sum(x<y for x,y in zip(a,b)),later=sum(x>y for x,y in zip(a,b)),
                paired_only=float(np.mean([1-x/y for x,y in usable])) if usable else None)


def main() -> None:
    raw_path = BASE/'harbor_engine_games.json'
    score_path = BASE/'harbor_engine.json'
    raw = json.loads(raw_path.read_text())
    score = json.loads(score_path.read_text())
    assert score['raw']==digest(raw_path) and score['code']==digest(ROOT/'experiments/harbor_engine_score.py')
    totals = bill(raw['streams'])
    tests = [row for block in raw['tests'].values() for row in block]
    totals['exams'] = len(tests)
    totals['calls'] = sum(totals[k] for k in ('paid','audit','exams'))
    assert totals['exams']==840 and totals['calls']==3480
    x = np.array([observation(r['history'],r['choices']) for r in tests])
    y = np.array([r['ranks'][1:] for r in tests])
    label = np.sign(y[:,:,R]-y[:,:,L])
    assert np.all(label!=0)
    conflict = label[:,0]!=label[:,1]
    assert int(conflict.sum())==score['opposite']
    guard,err = 0.,0.
    for i,seed in enumerate(score['seeds']):
        stream = raw['streams'][str(seed)]
        w,drift,margin = refit(stream['paths'])
        guard,err = max(guard,drift),max(err,margin)
        trial = score['trials']['active'][i]
        outcomes = []
        for k,key in [(stream['order'][0]-1,'old_curve'),(stream['order'][-1]-1,'curve')]:
            vals = x[:,k]@w.T
            pred = np.sign(vals[:,R]-vals[:,L])
            ok = pred==label[:,k,:,None]
            np.testing.assert_allclose(ok.mean((0,1)),trial[key],atol=1.e-12,rtol=0.)
            outcomes.append(ok[:,:,-1])
        assert abs(trial['joint']-np.mean((outcomes[0]&outcomes[1])[conflict]))<1.e-12
    tables = {k:{mode:threshold(rows,k/100) for mode,rows in score['trials'].items()}
              for k in range(78,83)}
    pair = {mode:{t:compare(tables[80]['active'][t],tables[80][mode][t]) for t in ('first','stable')}
            for mode in ('cold','full','matched')}
    result = dict(raw=score['raw'],score=digest(score_path),checker=digest(Path(__file__)),
                  totals=totals,guard=guard,max_margin_error=err,thresholds=tables,transfer=pair)
    payload = json.dumps(result,separators=(',',':'),allow_nan=False)+'\n'
    if OUT.exists():
        assert payload==OUT.read_text()
    else:
        OUT.write_text(payload)
    print(totals,guard,err,pair)
    for k,t in tables.items():
        print(k,{m:(v['held_n'],v['from_below']) for m,v in t.items()})


if __name__=='__main__':
    main()
