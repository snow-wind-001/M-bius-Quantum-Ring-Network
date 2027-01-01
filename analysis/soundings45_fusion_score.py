"""E45 extension. Blind grading for the full 18-state time/scope/sign experiment."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from analysis import soundings45_stream as main
from analysis.quay44_stream import winner, weights
from experiments import soundings45_fusion as run

OUT = run.env.DATA/'soundings45_fusion.json'
CONTRASTS = dict(semantic=('both','alias'),history=('both','reset'),hard=('both','hard'),
                 soft=('alias','hard'),name=('alias','reset'))


def signed(p: np.ndarray) -> np.ndarray:
    return p[...,:9]-p[...,9:]


def recognition(p: np.ndarray, truth: tuple) -> np.ndarray:
    """Unique MAP accuracies of the two axes, sign and full decision."""
    t,s,y = truth
    arr = p.reshape(2,3,3)
    return np.array([winner(arr.sum((0,2)))==t, winner(arr.sum((0,1)))==s,
                     winner(arr.sum((1,2)))==int(y<0), winner(p)==9*int(y<0)+3*t+s])


def evaluate(seed: int, mode: str, record: dict, cases: tuple) -> dict:
    x,_,answers,points,seen = cases
    for game in record['games']:
        board = run.env.GoBoard(10)
        for t,p in enumerate(game['history']):
            if 8<=t<=48 and t%4==0:
                assert main.previous.canonical(board) not in seen
            board.play(p)
        assert board.game_over and board.move_history[-2:]==[100,100]
    path,archive = [],[]

    def observe(i,phase,student):
        if phase == 'begin':
            path.append([student.post.copy()])
        elif phase == 'paid':
            path[i].append(student.post.copy())
        else:
            archive.append(np.stack([student.recall(j) for j in range(i+1)]))

    replay = run.rollout(seed,mode,saved=record,observe=observe)
    assert replay['worst']==record['worst'] and record['worst'] < 1.e-10
    raw = run.scores()
    credit = np.zeros((9,3,4),bool)
    hits = np.zeros((9,5,120),np.uint16)
    old = np.zeros((9,9,120),np.uint16)
    paid = np.zeros(9,np.int64)
    wrong = np.zeros(9,bool)
    mat = x.reshape(9,-1).T
    for i,(truth,(_,_,text)) in enumerate(run.tasks(seed)):
        wrong[i] = int(np.argmax(raw[text])) != truth[1]
        target = answers[truth[2]][run.env.AXES.index(truth[:2])]
        predictors = signed(np.asarray(path[i]))
        sealed = np.stack([v[i] for v in archive[i:]])
        assert np.max(np.abs(sealed-predictors[-1]))<1.e-10
        unique,inv = np.unique(np.concatenate((predictors,sealed)),axis=0,return_inverse=True)
        pred = (mat@unique.T).T.reshape(-1,360,16)
        result = main.spatial.base.ref.picks(pred,points)
        match = (result==target).reshape(-1,120,360).sum(-1)[inv.reshape(-1)]
        n = len(path[i])
        assert 2 <= n <= 5 and n==record['lessons'][i]['paid']+1
        paid[i] = n-1
        hits[i,:n] = match[:n]
        hits[i,n:] = match[n-1]
        old[i:,i] = match[n:]
        assert np.all(old[i:,i]==hits[i,-1])
        credit[i] = np.stack([recognition(path[i][j],truth) for j in (0,1,-1)])
    return dict(hits=hits,old=old,paid=paid,wrong=wrong,credit=credit)


def bootstrap(item: dict, users: np.ndarray, boards: np.ndarray) -> dict:
    """Compute integer opening totals before thresholding. Fees are per course."""
    outputs = {k:[] for k in ('all','first','middle','late')}
    grid = item['hits'].reshape(-1,120).astype(float)
    for start in range(0,len(users),64):
        weights = users[start:start+64]
        n = len(weights)
        totals = boards[start:start+n]@grid.T
        assert np.all(totals==np.rint(totals))
        hits = totals.astype(np.int64).reshape(n,18,9,5)
        first,last = main.earlier.deadline(hits)
        data = np.stack((np.broadcast_to(item['paid'],first.shape),first,last,hits[:,:,:,-1],
                         hits[:,:,:,-1]>=34560, hits[:,:,:,1],hits[:,:,:,2]),axis=-1)
        by_period = (data*weights[:,:,None,None]).reshape(n,18,3,3,7).sum((1,3))
        outputs['all'].append(by_period.sum(1))
        for j,group in enumerate(('first','middle','late')):
            outputs[group].append(by_period[:,j])
    return {k:np.concatenate(items) for k,items in outputs.items()}


def fixed_group(item: dict, sel: np.ndarray) -> dict:
    hits,paid = item['hits'][sel].sum(-1),item['paid'][sel]
    _,slow = main.earlier.deadline(hits)
    return dict(n=len(hits),paid=int(paid.sum()),passed=int((hits[:,-1]>=34560).sum()),
                score=float(hits[:,-1].mean()/43200),stable=float(slow.mean()),
                one=int((paid==1).sum()),recognition=item['credit'][sel].sum(0).tolist(),
                reached=((hits>=34560).cumsum(1)>0).sum(0).tolist())


def summarize(records: list, data: dict) -> dict:
    users,boards = weights()
    wrong = data['both']['wrong']
    assert wrong.sum()==27 and np.all(wrong[1::2]==0)
    stages = np.broadcast_to(np.arange(9)//3,wrong.shape)
    first = np.broadcast_to(np.arange(18)[:,None]%2==1,wrong.shape)
    masks = dict(initial_error=wrong,initial_correct=~wrong,lowest=first,second=~first,
                 all=stages>=0,first=stages==0,middle=stages==1,late=stages==2)
    draws = {m:bootstrap(d,users,boards) for m,d in data.items()}
    def estimate(payload):
        return {k:main.earlier.estimates(v,162 if k=='all' else 54) for k,v in payload.items()}
    result = dict(ledger={},estimate={},groups={},difference={},individual={},paired={},benefit={},
                  seeds=run.SEEDS,draws=2500,seed=main.paired.SEED,failure=5)
    for m,item in data.items():
        assert np.array_equal(item['wrong'],wrong)
        if m!='hard':
            np.testing.assert_array_equal(item['hits'][:,:3],data['both']['hits'][:,:3])
        ledger = main.base.old.sound39_score.account(records,m)
        games = [g for r in records for g in r[m]['games']]
        ledger.update(calls=sum(e['calls'] for g in games for e in g['events']),
                      moves=sum(len(g['history']) for g in games),
                      checks=sum(r[m]['checks'] for r in records),
                      worst=max(r[m]['worst'] for r in records))
        assert ledger['games']==216 and ledger['review'][1]==432 and ledger['actions']==1728
        assert ledger['paid'][1]==ledger['nonzero']==item['paid'].sum()
        result['ledger'][m] = ledger
        result['estimate'][m] = estimate(draws[m])
        result['groups'][m] = {k:fixed_group(item,sel) for k,sel in masks.items()}
        passed = item['hits'][:,:,-1].sum(-1)>=34560
        result['individual'][m] = dict(total=(item['paid'].sum(1)+24).tolist(),
            passed=passed.sum(1).tolist(),novel=passed[:,6:].sum(1).tolist())
    for key,(u,v) in CONTRASTS.items():
        d = estimate({k:value-draws[v][k] for k,value in draws[u].items()})
        result['difference'][key] = d
        left,right = (result['individual'][m] for m in (u,v))
        lower = np.array(left['total']) < np.array(right['total'])
        pair = dict(cheaper=int(lower.sum()),same=int((np.array(left['total'])==right['total']).sum()),
                    cheaper_and_novel=int((lower & (np.array(left['novel'])>=right['novel'])).sum()))
        for group in ('all','late'):
            pair[group] = main.transfer(*(data[m]['hits'][masks[group]].sum(-1)>=34560 for m in (u,v)))
        result['paired'][key] = pair
        late = d['late']
        result['benefit'][key] = dict(bill=d['all']['per_user'][2]<0.,speed=late['stable'][2]<0.,
            score=late['end'][1]>-.01,held=late['held'][1]>=-.05,invariant=True)
    return result


def run_all() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait',type=int,default=0)
    args = parser.parse_args()
    end = time.monotonic()+args.wait
    cases,keys = main.panels()['more'],run.sources()
    records,values = [],[]
    files = [Path(__file__),Path(run.__file__),Path(main.__file__),Path(main.earlier.__file__),
             Path('analysis/soundings45_fusion_plan.md'),main.spatial.OUT,main.spatial.ARCHIVE]
    for seed in run.SEEDS:
        paths = [run.DIR/f'{seed}_{m}.json' for m in run.ARMS]
        while not all(p.exists() for p in paths):
            if time.monotonic()>=end:
                raise FileNotFoundError([p for p in paths if not p.exists()])
            time.sleep(3)
        files.extend(paths)
        rows = {m:run.load(seed,m,keys) for m in run.ARMS}
        records.append(rows)
        values.append({m:evaluate(seed,m,r,cases) for m,r in rows.items()})
        print(seed,flush=True)
    data = {m:{k:np.stack([v[m][k] for v in values]) for k in values[0][m]} for m in run.ARMS}
    result = summarize(records,data)
    result['sources'] = {str(f):main.digest(f) for f in files}
    main.base.old.inlet40_score.save(OUT,result,data)
    print(result['benefit'])


if __name__=='__main__':
    run_all()
