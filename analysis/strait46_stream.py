"""Blind E46 exam, paired cost and retention tests from committed game logs."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from analysis import soundings45_fusion_score as prior, strait46_panel as exam
from analysis.inlet40_score import save
from analysis.quay44_account import transfer
from analysis.quay44_cycle_score import estimates
from analysis.quay44_stream import digest, paired, previous, weights
from analysis.sound39_score import account
from analysis.tide43_budget import deadline
from experiments import strait46_run as run

OUT = run.env.DATA/'strait46_stream.json'
PAIRS = dict(change=('switch','fixed'), transfer=('switch','reset'),
             power=('switch','blend'), scramble=('switch','shuffle'),
             fixed=('fixed','reset'), blend=('blend','reset'))
LIMIT = 34560


def groups() -> dict:
    """Each group is a common, fixed subset of 27 lessons per student."""
    phase = np.arange(27)//3+1
    first = np.arange(27)%3==0
    change = np.isin(phase,(4,6))
    return dict(all=phase>0, initial=phase==1, stable=np.isin(phase,(2,3)),
                repeat=phase==2, early=phase==3, change=change, shock=change&first,
                following=change&~first, recovery=np.isin(phase,(5,7)),
                novel=phase==8, wording=phase==9,**{f'p{k}':phase==k for k in range(1,10)})


def count_cases(vectors: np.ndarray, truth: tuple, panel: tuple) -> np.ndarray:
    """Score each [9] vector as 120 integer totals, one total per opening."""
    x,_,answers,points,_ = panel
    target = answers[truth[2]][run.env.AXES.index(truth[:2])]
    unique,idx = np.unique(vectors,axis=0,return_inverse=True)
    values = (x.reshape(9,-1).T@unique.T).T.reshape(-1,360,16)
    actions = exam.score.picks(values,points)
    return (actions==target).reshape(-1,120,360).sum(-1)[idx.reshape(-1)]


def grade(seed: int, mode: str, record: dict, panel: tuple) -> dict:
    """Replay beliefs after each answer and re-test every sealed course."""
    for game in record['games']:
        board = run.env.GoBoard(10)
        for t,p in enumerate(game['history']):
            if t in range(8,49,4):
                assert previous.canonical(board) not in panel[-1]
            board.play(p)
        assert board.game_over and board.move_history[-2:]==[100,100]
    paths,archive = [],[]
    def observe(i,phase,student):
        if phase=='begin':
            paths.append([student.post.copy()])
        elif phase=='paid':
            paths[i].append(student.post.copy())
        else:
            assert phase=='end'
            archive.append(np.stack([student.recall(j) for j in range(i+1)]))
    replay = run.rollout(seed,mode,saved=record,observe=observe)
    assert replay['worst']==record['worst']<1.e-10
    for name in ('peak','end','checks'):
        assert record[name]==replay[name]
    raw = {**run.old.scores(),**run.words.load()}
    hits = np.zeros((27,5,120),np.uint16)
    old = np.zeros((27,27,120),np.uint16)
    credit = np.zeros((27,5,4),bool)
    wrong = np.zeros(27,bool)
    routes = np.zeros((27,5,3))
    paid = np.zeros(27,np.int64)
    for i,(truth,(_,_,word)) in enumerate(run.tasks(seed)):
        wrong[i] = int(np.argmax(raw[word]))!=truth[1]
        n = len(paths[i])-1
        assert 2<=n<=4 and n==record['lessons'][i]['paid']
        paid[i] = n
        steps = np.minimum(np.arange(5),n)
        vectors = prior.signed(np.asarray(paths[i]))
        frozen = np.stack([v[i] for v in archive[i:]])
        assert np.max(np.abs(frozen-vectors[-1]))<1.e-10
        counts = count_cases(np.concatenate([vectors,frozen]),truth,panel)
        hits[i] = counts[steps]
        old[i:,i] = counts[n+1:]
        assert np.all(old[i:,i]==hits[i,-1])
        credit[i] = np.stack([prior.recognition(p,truth) for p in paths[i]])[steps]
        routes[i] = np.asarray(record['lessons'][i]['routes'])[steps]
        np.testing.assert_allclose(routes[i,0],routes[i,1],rtol=0.,atol=1.e-12)
    return dict(hits=hits,old=old,paid=paid,credit=credit,wrong=wrong,routes=routes)


def bootstrap(item: dict, users: np.ndarray, boards: np.ndarray) -> dict:
    """Resample learners and openings jointly before applying either deadline."""
    matrix = item['hits'].reshape(-1,120).astype(float)
    out = {k:[] for k in groups()}
    for start in range(0,len(users),64):
        w = users[start:start+64]
        totals = boards[start:start+len(w)]@matrix.T
        assert np.all(totals==np.rint(totals))
        hits = totals.astype(np.int64).reshape(len(w),18,27,5)
        first,last = deadline(hits)
        data = np.stack((np.broadcast_to(item['paid'],first.shape),first,last,hits[:,:,:,-1],
                         hits[:,:,:,-1]>=LIMIT, hits[:,:,:,1],hits[:,:,:,2]),axis=-1)
        weighted = (data*w[:,:,None,None]).sum(1)
        for k,selected in groups().items():
            out[k].append(weighted[:,selected].sum(1))
    return {k:np.concatenate(v) for k,v in out.items()}


def describe(item: dict, selected: np.ndarray) -> dict:
    hit = item['hits'][:,selected].sum(-1)>=LIMIT
    credit = item['credit'][:,selected]
    correct = credit[:,:,-1,1]
    wrong = item['wrong'][:,selected]
    return dict(count=int(hit.shape[0]*hit.shape[1]),
        reached=(hit.cumsum(-1)>0).sum((0,1)).tolist(),
        credit=credit.sum((0,1)).tolist(),wrong=int(wrong.sum()),
        corrected=int((wrong&correct).sum()),spoiled=int((~wrong&~correct).sum()),
        routes=item['routes'][:,selected].mean((0,1)).tolist(),
        paid=np.bincount(item['paid'][:,selected].ravel(),minlength=5).tolist())


def criteria(diff: dict, unchanged: bool) -> dict:
    change = diff['change']
    transfer = diff['transfer']
    novel = transfer['novel']
    return dict(faster_shift=change['change']['stable'][2]<0.,
                cheaper=transfer['all']['per_user'][2]<0.,
                faster_novel=novel['stable'][2]<0.,score=novel['end'][1]>-.01,
                held=novel['held'][1]>=-.05, old=unchanged,
                stable=change['stable']['held'][1]>=-.05, premium=change['all']['cost'][2]<=.25)


def summarize(records: list, data: dict) -> dict:
    users,boards = weights()
    masks = groups()
    draws = {m:bootstrap(v,users,boards) for m,v in data.items()}
    summary = dict(seeds=run.SEEDS,openings=120,draws=2500,seed=paired.SEED,failure=5,
                   estimate={},difference={},paired={},ledger={},individual={})
    intact = True
    for m,d in data.items():
        l = account(records,m)
        games = [g for r in records for g in r[m]['games']]
        rows = [lesson for r in records for lesson in r[m]['lessons']]
        l.update(calls=sum(e['calls'] for g in games for e in g['events']),
                 moves=sum(len(g['history']) for g in games),
                 checks=sum(r[m]['checks'] for r in records),worst=max(r[m]['worst'] for r in records))
        for name in ('begin_ns','seal_ns'):
            l[name] = np.percentile([r[name] for r in rows],[50,95]).tolist()
        assert l['games']==648 and l['actions']==5184 and l['review'][1]==1296
        assert l['paid'][1]==int(d['paid'].sum()) and l['nonzero']<=l['paid'][1]
        l['max_drop'] = max(int((d['hits'][:,j,-1].sum(-1).astype(np.int64)[:,None]
                                 -d['old'][:,j:,j].sum(-1).astype(np.int64)).max()) for j in range(27))
        assert l['max_drop']==0
        intact &= bool(l['max_drop']==0 and l['worst']<1.e-10)
        summary['ledger'][m] = l
        stats = {}
        for k,mask in masks.items():
            value = estimates(draws[m][k],18*int(mask.sum()))
            value.update(describe(d,mask))
            assert value['passed']==int((d['hits'][:,mask,-1].sum(-1)>=LIMIT).sum())
            assert value['tuition']==int(d['paid'][:,mask].sum())
            stats[k] = value
        summary['estimate'][m] = stats
        passed = d['hits'][:,:,-1].sum(-1)>=LIMIT
        summary['individual'][m] = dict(total=(d['paid'].sum(1)+72).tolist(),
            passed=passed.sum(1).tolist(),novel=passed[:,masks['novel']].sum(1).tolist())
    for key,(a,b) in PAIRS.items():
        contrasts = {k:r-draws[b][k] for k,r in draws[a].items()}
        delta = {k:estimates(r,18*int(masks[k].sum())) for k,r in contrasts.items()}
        for name in ('initial','early'):
            delta['novel_minus_'+name] = estimates(contrasts['novel']-contrasts[name],54)
        summary['difference'][key] = delta
        left,right = (summary['individual'][m] for m in (a,b))
        bill = np.subtract(left['total'],right['total'])
        kept = np.subtract(left['novel'],right['novel'])>=0
        pair = dict(cheaper=int((bill<0).sum()),same=int((bill==0).sum()),
                    cheaper_and_novel=int(((bill<0)&kept).sum()))
        for k in ('all','change','recovery','novel','wording'):
            pair[k] = transfer(*(data[m]['hits'][:,masks[k]].sum(-1)>=LIMIT for m in (a,b)))
        summary['paired'][key] = pair
    summary['gates'] = criteria(summary['difference'],intact)
    summary['passed'] = all(summary['gates'].values())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait',type=int,default=0)
    parser.add_argument('--first',action='store_true')
    args = parser.parse_args()
    end = time.monotonic()+args.wait
    keys = run.sources()
    cases = exam.cases()
    files = [Path(__file__),Path(run.__file__),Path(prior.__file__),Path(exam.__file__),
             exam.OUT,exam.ARCHIVE,Path('analysis/strait46_plan.md')]
    values,logs = [],[]
    for seed in run.SEEDS:
        paths = [run.DIR/f'{seed}_{m}.json' for m in run.MODES]
        while not all(p.exists() for p in paths):
            if time.monotonic()>end:
                raise FileNotFoundError([p for p in paths if not p.exists()])
            time.sleep(4)
        files.extend(paths)
        rows = {m:run.load(seed,m,keys) for m in run.MODES}
        batches = {m:grade(seed,m,v,cases) for m,v in rows.items()}
        for m,batch in batches.items():
            np.testing.assert_array_equal(batch['hits'][:3],batches['reset']['hits'][:3])
            np.testing.assert_array_equal(batch['wrong'],batches['reset']['wrong'])
            assert [g['history'] for g in rows[m]['games'][:4]]==[
                    g['history'] for g in rows['reset']['games'][:4]]
        values.append(batches)
        logs.append(rows)
        print(seed,flush=True)
        if args.first:
            return
    data = {m:{k:np.stack([s[m][k] for s in values]) for k in values[0][m]} for m in run.MODES}
    result = summarize(logs,data)
    result['sources'] = {str(f):digest(f) for f in files}
    save(OUT,result,data)
    print(result['gates'])


if __name__=='__main__':
    main()
