"""Repeated switches. Count every paid reply and re-examine every sealed lesson."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from analysis import quay44_stream as a
from analysis.tide43_budget import deadline
from experiments import quay44_cycle as cycle

OUT = cycle.env.DATA/'quay44_cycle.json'


def masks(schedules: list) -> dict:
    """Returns begin immediately after either disturbance. All other base periods are stable."""
    code = np.asarray(schedules)
    change = code == 'change'
    conflict = code == 'conflict'
    returns = (code == 'base') & np.column_stack((np.zeros(len(code),bool), (change|conflict)[:,:-1]))
    first = np.broadcast_to(np.arange(6)==0, code.shape)
    normal = (code == 'base') & ~first & ~returns
    out = dict(all=first|change|conflict|returns|normal, initial=first, stable=normal,
               change=change, conflict=conflict, recovery=returns)
    for k,mask in out.items():
        assert np.all(mask.sum(1)=={'all':6,'recovery':2}.get(k,1))
    for j in range(6):
        out[f'period{j+1}'] = np.broadcast_to(np.arange(6)==j,code.shape)
    out['first_nine'] = out['period1']|out['period2']|out['period3']
    out['last_nine'] = ~out['first_nine']
    return {k:np.repeat(mask,3,axis=1) for k,mask in out.items()}


def grade(trace: a.base.Trace, tasks: list, cases: tuple, words: dict) -> dict:
    """A frozen old readout must match the original lesson, even at integer-count level."""
    x,_,answers,points,_ = cases
    n = len(tasks)
    hits = np.zeros((n,5,120),np.uint16)
    old = np.zeros((n,n,120),np.uint16)
    paid = np.zeros(n,np.int64)
    for i,(truth,(axis,_,cue)) in enumerate(tasks):
        indexes = [j*3+words[cue] if axis == 0 else 3*words[cue]+j for j in range(3)]
        source = x[indexes].reshape(3,-1).T
        solution = answers[truth[2]][cycle.env.AXES.index(truth[:2])]
        path = a.base.signed(np.stack(trace.tracks[i]))
        archive = np.stack([later[i] for later in trace.old[i:]])
        assert np.max(np.abs(archive-path[-1])) < 1.e-10
        weights,reverse = np.unique(np.concatenate([path,archive]),axis=0,return_inverse=True)
        predicted = (source@weights.T).T.reshape(-1,360,16)
        correct = (a.base.old.space.picks(predicted,points) == solution).reshape(-1,120,360).sum(-1)
        by_time = correct[reverse.reshape(-1)]
        k = len(path)
        assert 3 <= k <= 5
        paid[i] = k-1
        hits[i,:k] = by_time[:k]
        hits[i,k:] = by_time[k-1]
        old[i:,i] = by_time[k:]
        assert np.all(old[i:,i] == hits[i,-1])
    return dict(paid=paid,hits=hits,old=old)


def count(seed: int, arm: str, logged: dict, tasks: list, cases: tuple, words: dict) -> tuple:
    trace = a.base.Trace()
    for game in logged['games']:
        board = cycle.env.GoBoard(10)
        for step,point in enumerate(game['history']):
            if 8 <= step <= 48 and step%4 == 0:
                assert a.previous.canonical(board) not in cases[-1]
            board.play(point)
        assert board.game_over and board.move_history[-2:] == [100,100]
    cycle.rollout(seed, arm, saved=logged, observer=lambda i,phase,s:trace.observe(phase,s))
    fields = grade(trace,tasks,cases,words)
    history = np.array([a.inspect(p,t) for p,t in zip(trace.tracks,tasks,strict=True)])
    return fields,history


def performance(data: dict, groups: dict, users: np.ndarray, openings: np.ndarray) -> dict:
    """Use the paired learner/opening weights for all groups, including staggered shifts."""
    paid = data['paid']
    hits = data['hits'].reshape(-1,120).astype(float)
    collected = {name:[] for name in groups}
    for start in range(0,len(users),64):
        w = users[start:start+64]
        n = len(w)
        observed = openings[start:start+n]@hits.T
        assert np.all(observed == np.rint(observed))
        totals = observed.astype(np.int64).reshape(n,18,18,5)
        initial,stable = deadline(totals)
        over = totals[:,:,:,-1] >= 34560
        columns = np.stack([np.broadcast_to(paid,initial.shape),initial,stable,
                            totals[:,:,:,-1], over, totals[:,:,:,1],totals[:,:,:,2]],-1)
        for name,mask in groups.items():
            block = ((w[:,:,None]*mask)[...,None]*columns).sum((1,2))
            collected[name].append(block)
    return {k:np.concatenate(blocks) for k,blocks in collected.items()}


def estimates(draws: np.ndarray, count: int) -> dict:
    out = {}
    for i,label in enumerate(('cost','n80','stable','end','held','first','second')):
        out[label] = a.paired.interval(draws[:,i],count*(43200 if i in (3,5,6) else 1))
    out['tuition'] = int(draws[0,0])
    out['passed'] = int(draws[0,4])
    out['per_user'] = a.paired.interval(draws[:,0],18)
    return out


def account(records: list, arm: str) -> dict:
    """The live ledger here covers eighteen courses per learner."""
    item = a.base.old.sound39_score.account(records,arm)
    guards = [log[arm]['guard'] for log in records]
    items = [e for log in records for g in log[arm]['games'] for e in g['events']]
    item['calls'] = sum(e['calls'] for e in items)
    item['field_ns'] = np.quantile([e['field_ns'] for e in items],[.5,.95]).tolist()
    item['min_ratio'] = min(v['ratio'] for v in guards)
    item['guard'] = {k:sum(v[k] for v in guards) for k in ('checks','clips','reversed')}
    item['anchors'] = sum(r['margin']>1.e-9 for log in records for r in log[arm]['lessons'])
    return item


def summarize(data: dict, paths: dict, entries: list, schedules: list) -> dict:
    users,boards = a.weights()
    groups = masks(schedules)
    stats = dict(schedules=schedules,draws=2500,seed=a.paired.SEED,students=18,openings=120,
                 failure=5,estimate={},difference={},ledger={},benefit={},individual={})
    records = [{name:r[name]['record'] for name in cycle.ARMS} for r in entries]
    for arm in cycle.ARMS:
        ledger = account(records,arm)
        ledger['control_peak'] = max(r[arm]['control']['peak'] for r in entries)
        ledger['control_end'] = max(r[arm]['control']['end'] for r in entries)
        rec = paths[arm]
        stats['ledger'][arm] = ledger
        stats['estimate'][arm] = {}
        stats['difference'][arm] = {}
        draws = performance(data[arm],groups,users,boards)
        if arm == 'linked':
            linked = draws
        for name,mask in groups.items():
            n = int(mask.sum())
            point = estimates(draws[name],n)
            point['count'] = n
            point['meaning'] = (rec[mask][:,:,0]==rec[mask][:,:,2]).sum(0).tolist()
            point['joint'] = (rec[mask][:,:,1]==rec[mask][:,:,3]).sum(0).tolist()
            stats['estimate'][arm][name] = point
            stats['difference'][arm][name] = estimates(linked[name]-draws[name],n)
        all_bills = data[arm]['paid'].sum(1)
        passed = data[arm]['hits'][:,:,-1].sum(-1)>=34560
        assert int(all_bills.sum()) == ledger['paid'][1] and ledger['review'][1] == 864
        assert stats['estimate'][arm]['all']['passed']==int(passed.sum())
        stats['individual'][arm] = dict(total=(all_bills+48).tolist(),passed=passed.sum(1).tolist())
        if arm != 'linked':
            overall = stats['difference'][arm]['all']
            stats['benefit'][arm] = dict(bill=overall['per_user'][2]<0.,
                speed=overall['stable'][2]<0., score=overall['end'][1]>-.01,
                held=overall['held'][1]>=-.05, invariant=True)
    return stats


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    cli.add_argument('--first',action='store_true')
    opts = cli.parse_args()
    limit = time.monotonic()+opts.wait
    cases,words,keys = a.exam(),cycle.env.lang.load(),cycle.sources()
    files = [Path(__file__), Path(cycle.__file__), Path(a.__file__),Path(a.deadlines.__file__),
             Path(a.paired.__file__), Path('analysis/quay44_cycle_plan.md'),a.spatial.OUT,a.spatial.ARCHIVE]
    rows,entries,schedules,track = [],[],[],[]
    for seed in cycle.SEEDS:
        paths = [cycle.DIR/f'{seed}_{arm}.json' for arm in cycle.ARMS]
        while not all(p.exists() for p in paths):
            if time.monotonic()>=limit:
                raise FileNotFoundError([p for p in paths if not p.exists()])
            time.sleep(4)
        files.extend(paths)
        lessons,schedule = cycle.curriculum(seed)
        records = {arm:cycle.load(seed,arm,keys) for arm in cycle.ARMS}
        counts,here = {},{}
        for arm in cycle.ARMS:
            counts[arm],here[arm] = count(seed,arm,records[arm]['record'],lessons,cases,words)
            np.testing.assert_array_equal(counts[arm]['hits'][0],counts['linked']['hits'][0])
            assert records[arm]['record']['games'][0]['history']==records['linked']['record']['games'][0]['history']
        rows.append(counts)
        entries.append(records)
        schedules.append(schedule)
        track.append(here)
        print(seed,flush=True)
        if opts.first:
            return
    data = {m:{k:np.stack([row[m][k] for row in rows]) for k in ('hits','paid','old')} for m in cycle.ARMS}
    paths = {m:np.stack([t[m] for t in track]) for m in cycle.ARMS}
    stats = summarize(data,paths,entries,schedules)
    stats['sources'] = {str(p):a.digest(p) for p in files}
    a.base.old.inlet40_score.save(OUT,stats,dict(data,trace=paths))
    print(stats['benefit'])


if __name__ == '__main__':
    main()
