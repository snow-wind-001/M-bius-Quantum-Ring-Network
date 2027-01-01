"""E43B. Archive retrieval under stable meaning, unannounced change and return."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from analysis import tide43_stream as main_score, tide43_intervals
from analysis.strait41_audit import canonical
from experiments import tide43_switch as run
from mqr.studies.tide43_mixture import SHARE, Recall, actor

ref,base = run.ref, main_score.base
digest = main_score.digest
OUT = ref.env.DATA/'tide43_switch.json'


def benefit(stats: dict, control: str, stage: str) -> dict:
    """Strict endorsement requires speed, positive accuracy, no extra cost and retention."""
    diff = stats['difference'][control]
    item = diff[stage]
    return dict(score=item['end'][1]>0.,speed=item['stable'][2]<0.,
                cost=item['cost'][2]<=0.,old=diff['all']['worst'][2]<.005)


def validate(games: list, seen: set) -> None:
    """Check every played move and all evaluation-time snapshots against both panels."""
    assert len(games)==21
    for game in games:
        board = ref.env.GoBoard(10)
        for t,p in enumerate(game['history']):
            if 8<=t<=48 and t%4==0:
                assert canonical(board) not in seen
            board.play(p)
        assert board.game_over and board.move_history[-2:]==[100,100]
        assert len(game['events'])==8


def replay(log: dict, tasks: list, mode: str, verify: bool) -> dict:
    """Replay only purchased evidence, with no imputation and no new teacher calls."""
    current = actor(mode)
    traces = {'main':base.Trace()}
    if mode=='bank' and verify:
        traces.update(fixed=base.Trace('fixed'),half=base.Trace('half'))
    def observe(phase):
        for obj in traces.values():
            obj.observe(phase,current)
    for i,(_,(_,name,_)) in enumerate(tasks):
        current.begin(name)
        observe('begin')
        for game in log['games']:
            if game['review'] or game['idx']!=i:
                continue
            for event in game['events']:
                if event['buy']:
                    x = np.asarray(event['x'])
                    a,b = event['ij']
                    current.update(x[b]-x[a],event['bit'])
                    observe('paid')
        row = log['lessons'][i]
        assert len(current.cards)==row['paid']
        if verify:
            np.testing.assert_allclose(current.post,row['post'],rtol=0.,atol=1.e-10)
            if isinstance(current,Recall):
                np.testing.assert_allclose(current.credit,row['end'],rtol=0.,atol=1.e-10)
        current.seal()
        observe('end')
    return traces


def summary(data: dict, logs: list, tasks: list, words: dict, arms: tuple) -> dict:
    stats = base.old.summarize(data)
    tide43_intervals.verify(data,tuple(m for m in arms if m!='bank'),stats)
    stats['diagnostic'] = base.breakdown(data,tasks,words)
    stats['gates'] = {m:main_score.checks(m,stats) for m in arms if m!='bank'}
    stats['ledger'] = {m:base.account(logs,m,tasks) for m in arms}
    stats['benefit'] = {m:{stage:benefit(stats,m,stage) for stage in ('middle','late','all')}
                        for m in arms if m!='bank'}
    stats['mixture'] = {}
    for m in arms:
        if m not in ('bank','fixed','no_old'):
            continue
        rows = [r[m]['lessons'] for r in logs]
        def collect(k):
            return np.array([[r[k] for r in row] for row in rows])
        weights,post,loss,experts = map(collect,('start','end','loss','experts'))
        start = np.full_like(weights,1./3)
        if m!='fixed':
            start[:,1:] = (1.-SHARE)*post[:,:-1]+SHARE/3.
        np.testing.assert_allclose(weights,start,rtol=0.,atol=1.e-11)
        mass = weights*np.exp(-experts)
        np.testing.assert_allclose(loss,-np.log(mass.sum(2)),rtol=0.,atol=1.e-11)
        np.testing.assert_allclose(post,mass/mass.sum(2,keepdims=True),rtol=0.,atol=1.e-11)
        # Forward sum over every source path; also compare with the cheapest penalized path.
        jump = np.full((3,3),1./3) if m=='fixed' else np.eye(3)*(1.-SHARE)+SHARE/3.
        total = np.exp(-experts[:,0])/3.
        best = experts[:,0]+np.log(3.)
        for c in range(1,9):
            total = (total@jump)*np.exp(-experts[:,c])
            best = (best[:,:,None]-np.log(jump)).min(1)+experts[:,c]
        path_error = np.abs(np.log(total.sum(1))+loss.sum(1))
        assert path_error.max()<1.e-10 and np.all(loss.sum(1)<=best.min(1)+1.e-10)
        stats['mixture'][m] = dict(mean_loss=loss.sum(1).mean(),mean_expert=experts.sum(1).mean(0).tolist(),
            max_path_error=path_error.max(),min_slack=(best.min(1)-loss.sum(1)).min(),
            mean_start=weights.reshape(len(rows),3,3,3).mean((0,2)).tolist(),
            mean_end=post.reshape(len(rows),3,3,3).mean((0,2)).tolist())
    return stats


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0,help='seconds to wait for all independently completed logs')
    deadline = time.monotonic()+cli.parse_args().wait
    words = ref.env.lang.load()
    keys = run.sources()
    original = ref.sources()
    seen = set()
    for panel in ('exam','online'):
        for row in main_score.tide43_score.panel.load(panel):
            hist = row['history']
            for n in (8,len(hist),len(hist)-4,len(hist)-8):
                seen.add(canonical(ref.env.restore(hist[:n])))
    cases = main_score.exam()
    prior = json.loads(main_score.OUT.read_bytes())
    logs,rows = [],[]
    files = [Path(__file__),Path(tide43_intervals.__file__),Path(main_score.__file__),Path(base.__file__),main_score.OUT,
             main_score.OUT.with_suffix('.npz'),main_score.tide43_score.ARCHIVE,
             Path('analysis/tide43_switch_plan.md'),Path('experiments/tide43_switch.py'),
             Path('mqr/studies/tide43_mixture.py')]
    for seed in run.SEEDS:
        while not all((run.DIR/f'{seed}_{m}.json').exists() for m in run.ARMS):
            if time.monotonic()>=deadline:
                raise FileNotFoundError(f'no complete logs for {seed}')
            time.sleep(3)
        fresh = {m:run.load(seed,m,keys) for m in run.ARMS}
        files.extend(run.DIR/f'{seed}_{m}.json' for m in run.ARMS)
        assert digest(ref.DIR/f'{seed}.json')==prior['files'][str(seed)]
        initial = ref.base.run.load(seed,original,ref.DIR)
        fresh['solo'] = initial['solo']
        run.rollout(seed,'solo',saved=fresh['solo'])
        for m in run.ARMS:
            validate(fresh[m]['games'],seen)
            for a,b in zip(fresh[m]['games'][:7],initial['bank']['games'][:7],strict=True):
                assert a['history']==b['history']
                for x,y in zip(a['events'],b['events'],strict=True):
                    assert all(x[k]==y[k] for k in ('points','ij','act','bit','buy'))
        shifted = run.tasks(seed)
        row = {}
        for m in ('bank','solo','latest','fixed','no_old','stable'):
            lessons = run.tasks(seed,False) if m=='stable' else shifted
            paths = replay(fresh[m],lessons,'bank' if m=='stable' else m,True)
            for src,path in paths.items():
                key = m if src=='main' else f'{m}_{src}'
                row[key] = base.grade(path,lessons,cases,key,words)
        for m in ('fixed','no_old','latest','solo'):
            path = replay(fresh['bank'],shifted,m,False)['main']
            row['same_'+m] = base.grade(path,shifted,cases,m,words)
            np.testing.assert_array_equal(row['same_'+m]['paid'],row['bank']['paid'])
        logs.append(fresh)
        rows.append(row)
        print(seed,flush=True)
    data = {m:{k:np.stack([r[m][k] for r in rows]) for k in rows[0][m]} for m in rows[0]}
    stable = {'bank':data.pop('stable')}
    with np.load(main_score.OUT.with_suffix('.npz'),allow_pickle=False) as archive:
        for dst,src in [('latest','bank'),('solo','solo'),('vote','vote')]:
            stable[dst] = {k:archive[f'{src}_{k}'] for k in ('paid','hits','old')}
    for k in stable['solo']:
        np.testing.assert_array_equal(data['solo'][k],stable['solo'][k])
    for m in ('bank','latest','fixed','no_old'):
        np.testing.assert_array_equal(data[m]['hits'][:,:3],data['solo']['hits'][:,:3])
    shifted = summary(data,logs,[run.tasks(s) for s in run.SEEDS],words,
                      ('bank','latest','solo','fixed','no_old'))
    # The unchanged solo actor never mixes new interpretations into old tasks. Its
    # hypothetical half-mixture reversal count belongs to A, not the relabeled world.
    shifted['ledger']['solo']['guard'].pop('reversed')
    stable_logs = []
    for s,entry in zip(run.SEEDS,logs,strict=True):
        a = ref.base.run.load(s,original,ref.DIR)
        stable_logs.append(dict(bank=entry['stable'],latest=a['bank'],solo=a['solo'],vote=a['vote']))
    other = summary(stable,stable_logs,[run.tasks(s,False) for s in run.SEEDS],words,
                    ('bank','latest','solo','vote'))
    result = dict(shift=shifted,stable=other,sources={str(p):digest(p) for p in files})
    data.update({'stable_'+m:arr for m,arr in stable.items()})
    base.old.inlet40_score.save(OUT,result,data)
    print(shifted['benefit'])


if __name__=='__main__':
    main()
