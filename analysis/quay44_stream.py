"""E44. Assess autonomous second questions, forward transfer, and read-only old lessons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from analysis import quay44_score as spatial, tide43_budget as deadlines
from analysis import tide43_intervals as paired, tide43_switch_score as previous
from analysis.estuary38_stats import STAGES
from experiments import quay44_run as run
from mqr.studies.crossing42_student import readout
from mqr.studies.quay44_student import actor

base, shared, digest = previous.base, previous.main_score, spatial.digest
OUT = run.ref.env.DATA/'quay44_stream.json'
LIVE = ('bank','joint','random','solo')


def exam() -> tuple:
    """Build both signed answer sets from an independently locked teaching-free exam."""
    spatial.check_inputs()
    raw = spatial.panel.load('online')
    signatures = json.loads(spatial.OUT.read_bytes())['sources']
    for file in (spatial.ARCHIVE, spatial.panel.PATHS['online']):
        assert signatures[file.name] == digest(file)
    points = np.array([r['points'] for r in raw])
    with np.load(spatial.ARCHIVE,allow_pickle=False) as archive:
        ordinary = base.old.space.fields(archive['online_more_scores'],points)
    teacher = base.old.space.fields(np.array([r['ownership'] for r in raw]),points,True)
    answers = {s:base.old.space.picks(s*teacher,points,True) for s in (1,-1)}
    clipped = ordinary.copy()
    clipped[3:6] = clipped[6:] = ordinary[:3]
    seen = set()
    for part in ('exam','online'):
        for row in spatial.panel.load(part):
            hist = row['history']
            for n in (8,len(hist),len(hist)-4,len(hist)-8):
                seen.add(previous.canonical(run.ref.env.restore(hist[:n])))
    return ordinary,clipped,answers,points,seen


def winner(values: np.ndarray) -> int:
    """A tie never counts as recognition of an underlying rule."""
    return int(values.argmax()) if np.sum(values.max()-values <= 1.e-10) == 1 else -1


def inspect(second: list, lesson: tuple) -> list:
    target, (axis,_,_) = lesson
    expected = target[axis]
    sign = int(target[2] < 0)
    out = []
    for index in (1,2,-1):
        p = second[index].reshape(2,3)
        out.append([winner(p.sum(0)), winner(p), expected, 3*sign+expected])
    return out


def trace(log: dict, lessons: list, mode: str, seed: int) -> tuple:
    """Recover decisions before consuming each bit and build explicitly separate controls."""
    current = actor(mode,seed=seed)
    main = base.Trace()
    extra = {}
    if mode == 'target':
        extra = {'safe':base.Trace(), 'half':base.Trace()}
    if mode in ('target','solo'):
        alternate = actor('solo' if mode == 'target' else 'target')
        key = 'same' if mode == 'target' else 'cross'
        extra[key] = base.Trace()
    answers = []
    for i,(_,(_,name,_)) in enumerate(lessons):
        current.begin(name)
        main.observe('begin',current)
        if mode in ('target','solo'):
            alternate.begin(name)
            extra[key].observe('begin',alternate)
        stored = log['lessons'][i]
        if mode != 'solo':
            np.testing.assert_allclose(stored['start'],current.credit,atol=1.e-10,rtol=0.)
        cards = []
        for game in log['games']:
            if game['idx'] != i or game['review']:
                continue
            for e in game['events']:
                x = np.asarray(e['x'])
                ij,act,buy,value = current.choose(x,e['points'])
                assert (ij,act,buy) == (e['ij'],e['act'],e['buy']) and abs(e['gain']-value)<1.e-9
                if not buy:
                    assert e['bit'] is None
                    continue
                a,b = ij
                delta = x[b]-x[a]
                cards.append((delta,e['bit'],int(e['points'][b]<e['points'][a])))
                current.update(delta,e['bit'])
                main.observe('paid',current)
                if mode in ('target','solo'):
                    alternate.update(delta,e['bit'])
                    extra[key].observe('paid',alternate)
        assert current.count == 16 and 2 <= len(cards) == stored['paid'] <= 4
        answers.append(cards)
        np.testing.assert_allclose(current.post,stored['post'],atol=1.e-10,rtol=0.)
        current.seal()
        main.observe('end',current)
        if mode != 'solo':
            np.testing.assert_allclose(stored['end'],current.credit,atol=1.e-10,rtol=0.)
        if mode in ('target','solo'):
            alternate.seal()
            extra[key].observe('end',alternate)
        if mode == 'target':
            for method in ('safe','half'):
                weights = [readout(current.read(j),current.distribution(alias),method)[0]
                           for j,alias in enumerate(current.aliases)]
                extra[method].old.append(np.stack(weights))
    if mode == 'target':
        for method in ('safe','half'):
            extra[method].tracks = main.tracks
        extra['counter'] = base.vote(answers,[l[1][1] for l in lessons])
    return main,extra


def grade_one(seed: int, logs: dict, shift: bool, cases: tuple, words: dict) -> tuple:
    lessons = run.tasks(seed,shift)
    traces,track = {},{}
    for arm in LIVE:
        mode = 'target' if arm == 'bank' else arm
        main,extra = trace(logs[arm],lessons,mode,seed)
        traces.update(extra)
        traces[arm] = main
        track[arm] = np.asarray([inspect(post,task) for post,task in zip(main.tracks,lessons,strict=True)])
    scores = {name:base.grade(t,lessons,cases,name,words) for name,t in traces.items()}
    for arm in LIVE:
        a = scores[arm]
        for i in range(9):
            assert np.all(a['old'][i:,i] == a['hits'][i,-1])
    for k in ('bank','same','cross','solo','safe','half'):
        np.testing.assert_array_equal(scores['bank']['hits'][:3], scores[k]['hits'][:3])
    for k in ('safe','half'):
        np.testing.assert_array_equal(scores['bank']['hits'],scores[k]['hits'])
    return scores,track


def weights() -> tuple:
    rng = np.random.default_rng(paired.SEED)
    def rows(size):
        return np.vstack([np.ones(size,dtype=np.int64),rng.multinomial(size,np.full(size,1./size),2500)])
    return rows(18),rows(120).astype(float)


def explain(track: dict, stage: slice, users: np.ndarray) -> dict:
    """One row per student. Compare arms unconditionally, never pool selected mistakes."""
    result,second = {},{}
    for arm,m in track.items():
        pred,joint,truth,both = m[:,stage].transpose(3,0,1,2)
        name = pred == truth
        second[arm] = name[:,:,1].sum(1)
        first_wrong = (pred[:,:,0] >= 0) & ~name[:,:,0]
        fixed = first_wrong & name[:,:,1]
        result[arm] = dict(n=int(first_wrong.size),name=name.sum((0,1)).tolist(),
                           joint=(joint == both).sum((0,1)).tolist(),
                           initial_ties=int((pred[:,:,0] == -1).sum()),
                           wrong=int(first_wrong.sum()),fixed=int(fixed.sum()),
                           survived=int((fixed & name[:,:,2]).sum()),
                           lost=int((name[:,:,0] & ~name[:,:,1]).sum()),
                           final_fixed=int((first_wrong & name[:,:,2]).sum()))
    for arm in second:
        result[arm]['delta'] = paired.interval(users@(second['bank']-second[arm]),result[arm]['n'])
    return result


def summarize(data: dict, track: dict, records: list, shift: bool, words: dict) -> dict:
    lessons = [run.tasks(s,shift) for s in run.SEEDS]
    stats = base.old.summarize(data)
    paired.verify(data,LIVE[1:],stats)
    users,boards = weights()
    stats['gates'] = {m:shared.checks(m,stats) for m in LIVE[1:]}
    stats['diagnostic'] = base.breakdown(data,lessons,words)
    stats['ledger'] = {m:base.account(records,m,lessons) for m in LIVE}
    stats['recognition'] = {stage:explain(track,sl,users) for stage,sl in STAGES.items()}
    diff = stats['difference']['joint']['middle']
    stats['second_test'] = dict(recognition=stats['recognition']['middle']['joint']['delta'][1]>0.,
                                accuracy=diff['end'][1]>-.01, cost=diff['cost'][2]<=0.,
                                retention=stats['estimate']['bank']['all']['worst'][0]==0.)
    stats['effects'] = shared.transfer.estimates(data,lessons)
    stats['four'] = {}
    for m in LIVE:
        stats['ledger'][m]['payments'] = np.bincount(data[m]['paid'].ravel(),minlength=5)[2:].tolist()
        assert stats['ledger'][m]['guard']['clips']==0
        clocks = deadlines.summarize(data[m],4,users,boards)
        if m == 'bank':
            target = clocks
        stats['four'][m] = {}
        for group,sl in STAGES.items():
            s = {}
            for kind in ('first','stable'):
                now = clocks[kind][:,sl]
                denom = 18*now.shape[1]
                s[kind] = paired.interval(now.sum(1),denom)
                s['delta_'+kind] = paired.interval((target[kind][:,sl]-now).sum(1),denom)
            stats['four'][m][group] = s
    return stats


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    cli.add_argument('--first',action='store_true')
    opts = cli.parse_args()
    deadline = time.monotonic()+opts.wait

    def wait(paths):
        while not all(p.exists() for p in paths):
            if time.monotonic() >= deadline:
                raise FileNotFoundError([str(p) for p in paths if not p.exists()])
            time.sleep(4)

    wait([spatial.OUT])
    cases = exam()
    keys = run.sources()
    words = run.ref.env.lang.load()
    files = [Path(x.__file__) for x in (spatial,deadlines,base,shared,previous,paired,run)]
    files += [Path(__file__),spatial.OUT,spatial.ARCHIVE, Path('analysis/quay44_plan.md')]
    combined = {'stable':[], 'shift':[]}
    for seed in run.SEEDS:
        paths = [run.DIR/f'{seed}_{m}.json' for m in run.ARMS]
        wait(paths)
        files.extend(paths)
        logs = {m:run.load(seed,m,keys) for m in run.ARMS}
        for record in logs.values():
            previous.validate(record['games'],cases[-1])
        for world in combined:
            suffix = '_shift' if world == 'shift' else ''
            records = {m:logs[('target' if m == 'bank' else m)+(suffix if m != 'solo' else '')] for m in LIVE}
            scores,track = grade_one(seed,records,world=='shift',cases,words)
            combined[world].append((scores,track,records))
        for arm in LIVE:
            a,b = [rows[-1][0][arm] for rows in combined.values()]
            k = 9 if arm == 'solo' else 3
            np.testing.assert_array_equal(a['hits'][:k],b['hits'][:k])
        print(seed,flush=True)
        if opts.first:
            return
    out,arrays = {},{}
    for world,entries in combined.items():
        rows,tracks,logs = zip(*entries,strict=True)
        data = {m:{k:np.stack([r[m][k] for r in rows]) for k in rows[0][m]} for m in rows[0]}
        track = {m:np.stack([t[m] for t in tracks]) for m in LIVE}
        out[world] = summarize(data,track,logs,world=='shift',words)
        arrays.update({world+'_'+m:v for m,v in data.items()})
        arrays[world+'_trace'] = track
        print(world,out[world]['second_test'],out[world]['gates']['solo'],flush=True)
    out['sources'] = {str(p):digest(p) for p in files}
    base.old.inlet40_score.save(OUT,out,arrays)


if __name__ == '__main__':
    main()
