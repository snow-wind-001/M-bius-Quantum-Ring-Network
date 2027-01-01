"""E45. Score matched students, including failures and all purchased reviews."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from analysis import soundings45_score as spatial
from analysis import quay44_cycle_score as earlier
from analysis.quay44_account import transfer
from analysis.quay44_stream import base, digest, inspect, paired, previous, weights
from experiments import soundings45_run as run

OUT = run.env.DATA/'soundings45_stream.json'
CONTRASTS = {
    'memory': ('pair_memory','pair_fresh'),
    'more_memory': ('more_memory','more_fresh'),
    'joint_memory': ('pair_joint','pair_reset'),
    'acquisition': ('pair_memory','pair_joint'),
    'fresh_acquisition': ('pair_fresh','pair_reset'),
    'readout': ('pair_memory','more_memory'),
    'fresh_readout': ('pair_fresh','more_fresh'),
    'readout_interaction': ('pair_memory','pair_fresh','more_memory','more_fresh'),
    'acquisition_interaction': ('pair_memory','pair_fresh','pair_joint','pair_reset'),
}


def panels() -> dict:
    """Regenerate both signs from integer teacher maps, including exact ties."""
    spatial.audit.verify()
    signed = json.loads(spatial.OUT.read_bytes())['sources']
    seen = set()
    for name,file in spatial.panel.PATHS.items():
        assert signed[file.name] == digest(file)
        for r in spatial.panel.load(name):
            h = r['history']
            for n in (8,len(h),len(h)-4,len(h)-8):
                seen.add(previous.canonical(run.env.restore(h[:n])))
    rows = spatial.panel.load('online')
    points = np.array([r['points'] for r in rows])
    teacher = spatial.base.ref.fields(np.array([r['ownership'] for r in rows]),points,True)
    answers = {s:spatial.base.ref.picks(s*teacher,points,True) for s in (1,-1)}
    assert int((answers[1] == answers[-1]).sum()) == 2
    assert digest(spatial.ARCHIVE) == signed[spatial.ARCHIVE.name]
    result = {}
    with np.load(spatial.ARCHIVE,allow_pickle=False) as data:
        for mode in ('pair','more'):
            x = spatial.base.ref.fields(data[f'online_{mode}_scores'],points)
            result[mode] = (x,None,answers,points,seen)
    return result


def grade(seed: int, mode: str, record: dict, cases: tuple, words: dict) -> tuple:
    """Check legal trajectories, archived signatures and exam isolation, in order."""
    trace = base.Trace()
    for game in record['games']:
        board = run.env.GoBoard(10)
        for t,p in enumerate(game['history']):
            if 8 <= t <= 48 and t%4 == 0:
                assert previous.canonical(board) not in cases[-1]
            board.play(p)
        assert board.game_over and board.move_history[-2:] == [100,100]
    run.rollout(seed,mode,saved=record,observer=lambda i,event,s:trace.observe(event,s))
    tasks = run.curriculum(seed)
    result = earlier.grade(trace,tasks,cases,words)
    assert tuple(result['paid']) == tuple(x['paid'] for x in record['lessons'])
    checks = np.array([inspect(x,y) for x,y in zip(trace.tracks,tasks,strict=True)])
    return result,checks


def masks() -> dict:
    """By period, plus the two switches, the two restores and the final novel block."""
    groups = dict(all=range(6), change=(1,3), recovery=(2,4), novel=(5,))
    groups.update({f'period{i+1}':(i,) for i in range(6)})
    period = np.broadcast_to(np.arange(18)//3,(18,18))
    return {name:np.isin(period,list(ids)) for name,ids in groups.items()}


def differences(blocks: dict, names: tuple, group: str) -> np.ndarray:
    """Subtract matched outcomes before taking any bootstrap quantiles."""
    out = blocks[names[0]][group]-blocks[names[1]][group]
    if len(names) == 4:
        out -= blocks[names[2]][group]-blocks[names[3]][group]
    return out


def summarize(data: dict, track: dict, entries: list) -> dict:
    users,boards = weights()
    groups = masks()
    records = [{m:record[m]['record'] for m in run.ARMS} for record in entries]
    result = dict(seeds=run.SEEDS,openings=120,failure=5,draws=2500,seed=paired.SEED,
                  estimate={},difference={},ledger={},individual={},benefit={},paired={})
    blocks = {}
    for m in run.ARMS:
        ledger = earlier.account(records,m)
        ledger['control_peak'] = max(e[m]['control']['peak'] for e in entries)
        ledger['control_end'] = max(e[m]['control']['end'] for e in entries)
        ledger['moves'] = sum(len(g['history']) for r in records for g in r[m]['games'])
        ledger['first_correct'] = sum(g['events'][0]['act']==g['events'][0]['bit']
                                      for r in records for g in r[m]['games'] if not g['review'])
        assert ledger['games']==432 and ledger['actions']==3456 and ledger['review'][1]==864
        assert ledger['nonzero']==ledger['paid'][1]==int(data[m]['paid'].sum())
        result['ledger'][m] = ledger
        blocks[m] = earlier.performance(data[m],groups,users,boards)
        result['estimate'][m] = {}
        reached = data[m]['hits'].sum(-1) >= 34560
        for group,mask in groups.items():
            item = earlier.estimates(blocks[m][group],int(mask.sum()))
            item['reached'] = reached[mask].cumsum(1).astype(bool).sum(0).tolist()
            t = track[m][mask]
            item['meaning'] = (t[:,:,0]==t[:,:,2]).sum(0).tolist()
            item['joint'] = (t[:,:,1]==t[:,:,3]).sum(0).tolist()
            item['count'] = int(mask.sum())
            assert item['passed']==int(reached[mask][:,-1].sum())
            assert item['tuition']==int(data[m]['paid'][mask].sum())
            result['estimate'][m][group] = item
        result['individual'][m] = dict(total=(data[m]['paid'].sum(1)+48).tolist(),
             passed=reached[:,:,-1].sum(1).tolist(),novel=reached[:,15:,-1].sum(1).tolist())
    for key,names in CONTRASTS.items():
        d = {group:earlier.estimates(differences(blocks,names,group),int(mask.sum()))
             for group,mask in groups.items()}
        result['difference'][key] = d
        trend = differences(blocks,names,'novel')[:,0]-differences(blocks,names,'period1')[:,0]
        d['late_minus_early'] = paired.interval(trend,54)
        if len(names) == 4:
            continue
        bill = d['all']['per_user']
        novel = d['novel']
        result['benefit'][key] = dict(bill=bill[2]<0.,speed=novel['stable'][2]<0.,
                                     score=novel['end'][1]>-.01,held=novel['held'][1]>=-.05,
                                     trend=d['late_minus_early'][2]<0.,invariant=True)
        l,r = (result['individual'][m] for m in names)
        cheaper = np.array(l['total'])<np.array(r['total'])
        pair = dict(cheaper=int(cheaper.sum()),same=int((np.array(l['total'])==r['total']).sum()),
                    cheaper_and_novel=int((cheaper & (np.array(l['novel'])>=r['novel'])).sum()),
                    cheaper_and_passed=int((cheaper & (np.array(l['passed'])>=r['passed'])).sum()))
        for group in ('all','novel','change','recovery'):
            pair[group] = transfer(*(data[m]['hits'][groups[group]].sum(-1)>=34560 for m in names))
        result['paired'][key] = pair
    return result


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    cli.add_argument('--first',action='store_true')
    args = cli.parse_args()
    limit = time.monotonic()+args.wait
    cases,words = panels(),run.env.lang.load()
    keys = {k:run.sources(k) for k in cases}
    files = [Path(__file__),Path(run.__file__),Path(earlier.__file__),Path(paired.__file__),
             Path('analysis/quay44_account.py'),Path('analysis/quay44_stream.py'),
             Path('analysis/soundings45_plan.md'),spatial.OUT,spatial.ARCHIVE]
    rows,details,entries = [],[],[]
    for seed in run.SEEDS:
        paths = [run.DIR/f'{seed}_{m}.json' for m in run.ARMS]
        while not all(p.exists() for p in paths):
            if time.monotonic()>=limit:
                raise FileNotFoundError([p for p in paths if not p.exists()])
            time.sleep(4)
        files.extend(paths)
        records,measures,track = {},{},{}
        for arm in run.ARMS:
            name,mode = arm.split('_')
            records[arm] = run.load(seed,arm,keys[name])
            measures[arm],track[arm] = grade(seed,mode,records[arm]['record'],cases[name],words)
        for names in (CONTRASTS['more_memory'],CONTRASTS['memory'],CONTRASTS['joint_memory']):
            u,v = names
            np.testing.assert_array_equal(measures[u]['hits'][:3],measures[v]['hits'][:3])
            assert [g['history'] for g in records[u]['record']['games'][:4]] == [
                    g['history'] for g in records[v]['record']['games'][:4]]
        rows.append(measures)
        details.append(track)
        entries.append(records)
        print(seed,flush=True)
        if args.first:
            return
    data = {m:{k:np.stack([r[m][k] for r in rows]) for k in ('hits','old','paid')} for m in run.ARMS}
    traces = {m:np.stack([r[m] for r in details]) for m in run.ARMS}
    result = summarize(data,traces,entries)
    result['sources'] = {str(f):digest(f) for f in files}
    base.old.inlet40_score.save(OUT,result,dict(data,trace=traces))
    print(result['benefit'])


if __name__=='__main__':
    main()
