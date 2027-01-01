"""E38. Restart E37 students after each seal and independently reconstruct the old exams."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from time import perf_counter_ns as clock

import numpy as np

from analysis import berth_score as previous
from experiments import berth_run as run
from mqr.go import GoBoard
from mqr.studies.berth_student import Field, SnapshotRing, design
from mqr.studies.estuary38_store import (
    BLOCK_BYTES, CAP, MIN_SAVING, Dormant, StoredField, check, commit, dumps, loads, read,
)
from mqr.studies.harbor_engine import proposal
from mqr.studies.keel_agent import Delay

ENV = run.env
ROOT = Path(__file__).resolve().parents[1]
OUT = ENV.DATA/'estuary38_store.json'
TIMES = ENV.DATA/'estuary38_store_times.json'
E37 = ROOT/'analysis/berth_SHA256SUMS'
RECORDED = {line.split('  ',1)[1]:line.split('  ',1)[0] for line in E37.read_text().splitlines()}
PRIOR = json.loads(previous.OUT.read_bytes())


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def manifest() -> dict:
    names = ('analysis/estuary38_store_plan.md', 'mqr/studies/estuary38_store.py',
             'analysis/estuary38_store_replay.py', 'analysis/berth_SHA256SUMS')
    frozen = (previous.OUT, previous.ARRAYS, ENV.lang.FILE, Path(previous.__file__))
    for path in frozen:
        check(RECORDED[str(path.relative_to(ROOT))] == digest(path),'E37 source mismatch')
    check(PRIOR['arrays'] == digest(previous.ARRAYS),'E37 scores changed')
    return {n:digest(ROOT/n) for n in names}


def teaching(seed: int) -> dict:
    path = run.DIRECTORY/f'{seed}.json'
    check(digest(path)==PRIOR['games'][str(seed)],'Invalid public classroom')
    a = json.loads(path.read_bytes())
    check(a['seed']==seed,'Wrong seed')
    for k,d in a['inputs'].items():
        # No invocation of the teacher or external checkpoint access.
        if k not in ('engine','weights'):
            check(digest(ROOT/k)==d,f'Source mismatch {k}')
    return a['arms']


def exam() -> tuple:
    rows = {}
    for name,expected in PRIOR['exams'].items():
        path = ENV.EXAMS/name
        check(digest(path)==expected,'Bad examination checksum')
        for i,r in json.loads(path.read_bytes())['records'].items():
            check(int(i) not in rows and len(r)==3,'Bad examination order')
            rows[int(i)] = r
    check(len(rows)==ENV.N,'Wrong number of opening families')
    return previous.exam_data([g for i in range(ENV.N) for g in rows[i]])


def same(a: np.ndarray, b: np.ndarray) -> None:
    check(a.dtype == b.dtype and a.shape == b.shape and a.tobytes()==b.tobytes(),
          'The checkpoint changed the readout or learning state')


def compare_models(reference: Field, restored: StoredField) -> None:
    same(reference.w,restored.w)
    same(reference.h,restored.h)
    check(reference.updates==restored.updates and reference.drift==restored.drift,
          'Wrong optimizer history')


def play(game: dict, number: int, key: tuple, language: dict, pair: list, stats: dict,
         anchors: list, times: dict) -> None:
    review = game['review']
    lag,space = map(language.__getitem__,key)
    b,delay,ring = GoBoard(10),Delay(8),SnapshotRing()
    for t,p in enumerate(game['history']):
        if 8 <= t <= 48 and t%4==0:
            ring.push(b,delay)
        if t in ENV.TIMES:
            i = ENV.TIMES.index(t)
            event = game['events'][i]
            pts = event['points']
            check(all(b.is_legal(a) for a in pts),'Invalid menu')
            old,recent = ring.read(lag)
            x = design(old,recent,pts,space)
            paid = (number+i)%2==0 and not review
            answers = []
            for student in pair:
                w = student.recall(key) if review else student.w
                act,margin = proposal(x,w,pts)
                score = student.value(x) if paid else None
                answers.append((act,margin,score,paid and score>=run.PRICE))
            check(answers[0]==answers[1],'Changed action or offer')
            act,margin,score,buy = answers[0]
            check(act == event['act'] and pts[act]==p and buy == event['buy'],'Changed paid stream')
            check(abs(margin-event['margin']) <= 1.e-8 and
                  (abs(score-event['score']) <= 1.e-8 if paid else event['score'] is None),
                  'Wrong original margin or price')
            stats['actions'] += 1
            stats['reviews'] += int(review)
            stats['offers'] += int(paid)
            if buy:
                label = event['ranks']
                updates = [s.learn(x,label) for s in pair]
                check(updates[0]==updates[1],'Changed optimizer')
                np.testing.assert_allclose(updates[0],event['change'],rtol=1.e-8,atol=1.e-8)
                compare_models(*pair)
                stats['paid'] += 1
                if stats['retired']:
                    stats['after'] += 1
                    stats['after_nonzero'] += int(updates[0][0]>0.)
                for row,target in anchors:
                    delta = abs(float(row @ pair[1].w)-target)
                    stats['max_margin_drift'] = max(stats['max_margin_drift'],delta)
                    check(delta<1.e-8,'Old protected margin violated')
        b.play(p)
        delay.push(p)
    check(b.game_over and game['history'][-2:]==[100,100],'Incomplete game')


def sitting(seed: int, mode: str, events: dict, language: dict, scores: tuple,
            exam_data: tuple, path: Path, times: dict) -> dict:
    pair = [Field(mode,seed), StoredField(mode,seed)]
    tasks = ENV.curriculum(seed)
    result = dict(seed=seed, mode=mode, actions=0, reviews=0, offers=0, paid=0,
                  after=0, after_nonzero=0, retired=0, max_margin_drift=0.,
                  norms=0, wake=0, restored=0, packed=[], costs=[], float32_changes=0,
                  h_asymmetric=0, old_comparisons=0, cold_comparisons=0)
    current_id = None
    n = 0
    snapshots,anchors = [],[]
    for i,(_,key,_) in enumerate(tasks):
        for student in pair:
            tic = clock()
            student.begin(key)
            times[mode+'_'+('ref_open' if student is pair[0] else 'open')].append(clock()-tic)
        del student
        for name in ('w','h','center','base','c','z'):
            same(getattr(pair[0],name),getattr(pair[1],name))
        for _ in range(3):
            g = events['games'][n]
            check(not g['review'],'Wrong class')
            play(g,n,key,language,pair,result,anchors,times)
            n += 1
        tic = clock()
        count = pair[0].seal()
        times[mode+'_ref_seal'].append(clock()-tic)
        tic = clock()
        nrows = pair[1].seal()
        times[mode+('_full' if (i+1)%CAP == 0 else '_partial')].append(clock()-tic)
        check(count==nrows==events['counts'][i],'Missing old normal')
        result['norms'] += nrows
        history = pair[1].archive.last
        if history is not None:
            result['packed'].append(history)
            result['retired'] += int(history['reason']=='retired')
            values = np.vstack([np.vstack(pair[0].archive.read(k))
                                for k in list(pair[0].archive.keys)[-CAP:]])
            err = values != values.astype(np.float32).astype(float)
            result['float32_changes'] += int(err.sum())
        model = pair[1]
        result['h_asymmetric'] += int(not np.array_equal(model.h,model.h.T))
        before = model.measure()
        tic = clock()
        blob = dumps(model)
        commit(path, blob, current_id)
        times[mode+'_save'].append(clock()-tic)
        current_id = blob[:32]
        result['costs'].append([pair[0].measure(), before, len(blob)])
        del blob,model,pair[1]
        tic = clock()
        rebuilt,note = loads(read(path))
        times[mode+'_restart'].append(clock()-tic)
        check(not note and rebuilt.measure()==before,'State length changed')
        check(dumps(rebuilt)[:32] == current_id,'Noncanonical checkpoint')
        result['restored'] += 1
        pair.append(rebuilt)
        del rebuilt
        compare_models(*pair)
        same(pair[0].archive.constraints(),pair[1].archive.constraints())
        w,rows = pair[0].archive.read(key)
        anchors.extend((r,float(r@w)) for r in rows)
        old_readouts = []
        for _,old,_ in tasks[:i+1]:
            ref = pair[0].archive.read(old)
            actual = pair[1].archive.read(old)
            for u,v in zip(ref,actual,strict=True):
                same(u,v)
            tic = clock()
            ref_score = pair[0].recall(old)
            times[mode+'_ref_recall'].append(clock()-tic)
            tic = clock()
            got = pair[1].recall(old)
            dt = clock()-tic
            page = pair[1].archive.keys[old][0]
            sleeping = isinstance(pair[1].archive.blocks[page],Dormant)
            if sleeping:
                times[mode+'_wake'].append(dt)
                result['wake'] += 1
            same(ref_score,got)
            old_readouts.append((got,sleeping))
        snapshots.append(old_readouts)
        if i%3 == 2:
            g = events['games'][n]
            check(g['review'],'Expected review')
            play(g,n,tasks[i//3][1],language,pair,result,anchors,times)
            n += 1
    check(n==len(events['games'])==30 and result['paid']==events['updates'],'Wrong total')
    check(pair[0].measure()==events['final'],'E37 storage mismatch')
    result['peaks'] = [s.peak for s in pair]

    # The evaluator first sees the student after the final teaching update.
    old_hits, denominators = scores
    x,gap,tie,_ = exam_data
    for j,(truth,words,_) in enumerate(tasks):
        label = previous.task_id(*truth)
        query = previous.task_id(*[language[t] for t in words])
        weights = np.vstack([snapshots[k][j][0] for k in range(j,9)])
        counts = previous.compare(x[query],weights,gap[label],tie)
        np.testing.assert_array_equal(counts,old_hits[j:,j])
        size = int(denominators[j].sum())
        result['old_comparisons'] += size*(9-j)
        result['cold_comparisons'] += size*sum(snapshots[k][j][1] for k in range(j,9))
    return result


def summary(rows: list) -> dict:
    costs = np.array([r['costs'] for r in rows])
    pages = [e for r in rows for e in r['packed']]
    names = ('actions','reviews','offers','paid','after','after_nonzero','retired','norms',
             'wake','restored','float32_changes','h_asymmetric','old_comparisons','cold_comparisons')
    return dict(**{name:sum(r[name] for r in rows) for name in names},
                n=len(rows), pages=len(pages), reasons=dict(Counter(e['reason'] for e in pages)),
                thresholds={str(p):sum(e['saving']>=p for e in pages)
                            for p in (0,1024,MIN_SAVING,8192,16384,BLOCK_BYTES)},
                candidate_mean=np.mean([e['candidate_lengths'] for e in pages],0).tolist(),
                learners_after=sum(r['after_nonzero']>0 for r in rows),
                drift=max(r['max_margin_drift'] for r in rows),
                end=costs[:,-1].mean(0).tolist(), cumulative=costs.sum(1).mean(0).tolist(),
                peak=np.max([r['peaks'] for r in rows],0).tolist())


def save(path: Path, record: dict) -> None:
    if path.exists():
        check(json.loads(path.read_bytes())==record,'Public replay mismatch')
    else:
        with path.open('x') as f:
            json.dump(record,f,allow_nan=False,indent=1)


def main() -> None:
    lock = manifest()
    lang = ENV.lang.load()
    test = exam()
    rows = {m:[] for m in run.ARMS}
    times = defaultdict(list)
    with np.load(previous.ARRAYS,allow_pickle=False) as z:
        scores = {m:(z[m+'_old'],z[m+'_den']) for m in run.ARMS}
    with tempfile.TemporaryDirectory(prefix='estuary38_store_') as tmp:
        for idx,seed in enumerate(ENV.SEEDS):
            events = teaching(seed)
            for mode in run.ARMS:
                row = sitting(seed,mode,events[mode],lang,tuple(a[idx] for a in scores[mode]),
                              test,Path(tmp)/f'{mode}{seed}',times)
                rows[mode].append(row)
            print(seed,flush=True)
    agg = {m:summary(vals) for m,vals in rows.items()}
    check(manifest()==lock,'Input changed')
    save(OUT,dict(inputs=lock,rows=rows,summary=agg))
    if not TIMES.exists():
        values = {k:[len(v),*np.percentile(np.asarray(v)/1000,[50,95]).tolist()]
                  for k,v in times.items()}
        save(TIMES,dict(source=digest(OUT),us=values,ns=times))
    print(json.dumps(agg,indent=1))


if __name__ == '__main__':
    main()
