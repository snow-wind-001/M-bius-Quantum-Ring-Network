"""E37 blind exam. Assess the sealed paths only, never send scores to the policy."""
from __future__ import annotations

from hashlib import sha256
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing

import numpy as np

from analysis.berth_stats import summarize
from experiments import berth_run as run
from mqr.studies.arc_engine import L, R, require
from mqr.studies.berth_student import Field, design
from mqr.studies.keel_agent import Delay

env = run.env
OUT = env.DATA/'berth_score.json'
ARRAYS = OUT.with_suffix('.npz')
SHADOW = dict(copy='reset', spin='spin', free='free')
MODES = (*run.ARMS, *SHADOW)


def digest(path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def task_id(t: int, j: int) -> int:
    return 3*t+j


def exam_data(records: list | None = None) -> tuple:
    """Reconstruct historical inputs from public games via direct FIFO, no learner snapshot."""
    views, ranks, points, positions = [], [], [], set()
    for record in (env.load() if records is None else records):
        h, pts = record['history'], record['points']
        b = env.restore(h)
        require(all(b.is_legal(p) for p in pts),'illegal option')
        positions.add(b.position_key())
        obs = []
        for t in range(3):
            history = h[:len(h)-4*t]
            old = env.restore(history)
            d = Delay(8, fifo=True)
            for p in history:
                d.push(p)
            obs.extend(design(old,d,pts,j) for j in range(3))
        views.append(obs)
        ranks.append(np.array(record['ranks']).reshape(9,16))
        points.append(pts)
    x = np.asarray(views).transpose(1,0,2,3).copy()
    rank = np.asarray(ranks).transpose(1,0,2)
    gap = np.sign(rank[:,:,R]-rank[:,:,L]).astype(np.int8)
    points = np.asarray(points)
    return x, gap, points[:,R]<points[:,L], positions


def compare(x: np.ndarray, weights: np.ndarray, y: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """Return [snapshots,openings] strict hits. Account for rotation noise only near exact ties."""
    require(x.shape[:2]==(3*env.N,16) and y.shape==tie.shape==(3*env.N,120),'exam shapes')
    out = []
    for start in range(0,len(weights),16):
        w = weights[start:start+16]
        s = (x.reshape(-1,x.shape[-1]) @ w.T).T.reshape(len(w),3*env.N,16)
        d = s[:,:,R]-s[:,:,L]
        right = np.where(abs(d)<1.e-12,tie,d>0)
        hit = np.sum((right==(y>0)) & (y!=0),axis=2)
        out.append(hit.reshape(len(w),env.N,3).sum(2))
    return np.concatenate(out).astype(np.uint16)


def traces(seed: int, mode: str, log: dict, language: dict, direct: bool = False) -> tuple:
    """Reconstruct actual arms, and retrain challengers on keep's identical paid feature/rank pairs."""
    tasks = env.curriculum(seed)
    paths = []
    learner = Field(SHADOW[mode],seed) if mode in SHADOW else None
    archive = []
    drift = 0.
    anchors = []
    def observe(i,stage,model,*args):
        nonlocal drift
        s = learner or model
        if stage=='begin':
            if learner:
                s.begin(tasks[i][1])
            paths.append([s.w.copy()])
        if stage=='paid':
            if learner:
                s.learn(*args)
            paths[i].append(s.w.copy())
        if stage=='end':
            if learner:
                s.seal()
            w,r = s.archive.read(tasks[i][1])
            anchors.extend((v, float(v @ w)) for v in r)
            archive.append([s.recall(t[1]) for t in tasks[:i+1]])
        for v,value in anchors:
            drift = max(drift, abs(v @ s.w-value))
    run.rollout(seed,'keep' if learner else mode,language,replay=log,direct=direct,observer=observe)
    require(drift < 1.e-8, 'old margin')
    return paths, archive, drift


def evaluate(seed: int, mode: str, log: dict, language: dict, exam: tuple) -> tuple:
    tasks = env.curriculum(seed)
    paths, archive, drift = traces(seed, mode, log, language)
    if mode=='keep':
        other, table, _ = traces(seed, mode, log, language, True)
        for a,b in zip(paths+archive,other+table,strict=True):
            np.testing.assert_allclose(a,b,atol=1.e-8,rtol=1.e-8)
    x, gap, tie, _ = exam
    hits = np.zeros((9,13,env.N),np.uint16)
    old = np.zeros((9,9,env.N),np.uint16)
    den = np.zeros((9,env.N),np.uint16)
    paid = np.array([len(p)-1 for p in paths])
    diag = np.empty((9,6))
    for i,(target, words, test) in enumerate(tasks):
        label = task_id(*target)
        t,j = (language[word] for word in words)
        a,b = (language[word] for word in test)
        y = gap[label]
        den[i] = np.sum(y.reshape(env.N,3,-1)!=0,axis=(1,2))
        last = np.stack([archive[k][i] for k in range(i,9)])
        weights = np.vstack((paths[i],last))
        counts = compare(x[task_id(t,j)],weights,y,tie)
        n = len(paths[i])
        hits[i,:n] = counts[:n]
        hits[i,n:] = counts[n-1]
        old[i:,i] = counts[n:]
        require(np.array_equal(old[i,i],hits[i,-1]), 'snapshot drift')
        test_targets = ((a,b),(0,j),((t+1)%3,j),(t,(j+1)%3),target)
        for col,query in enumerate(test_targets):
            diag[i,col] = compare(x[task_id(*query)],last[-1:],y,tie).sum()/den[i].sum()
        diag[i,-1] = old[-1,i].sum()/den[i].sum()
    return dict(paid=paid,den=den,hits=hits,old=old),diag,drift


def ledger(games: list, test_positions: set) -> dict:
    review, overlap, decisions = [], 0, 0
    purchase, train, times, samples = [], [], [], []
    for g in games:
        b = env.GoBoard(10)
        for i,p in enumerate(g['history']):
            if i in env.TIMES:
                overlap += int(b.position_key() in test_positions)
                decisions += 1
            b.play(p)
        require(b.game_over,'ended')
        for e in g['events']:
            times.append(e['ns'][0])
            if e['score'] is not None:
                purchase.append(e['ns'][1])
            if e['buy']:
                train.append(e['ns'][2])
                samples.append(e['change'][0])
            r = e['ranks']
            if g['review']:
                if r[0]!=r[1]:
                    review.append(int((r[1]>r[0])==bool(e['act'])))
            else:
                require((r is not None)==e['buy'],'unsolicited label')
    return dict(review=[sum(review),len(review)], n=decisions, overlap=overlap,
                infer=times, choose=purchase, train=train, steps=samples)


def aggregate(records: list) -> dict:
    result = {}
    for name in run.ARMS:
        items = [v[name] for v in records]
        raw = [r['meta'] for r in items]
        out = {k:sum(g[k] for g in raw) for k in ('n','overlap')}
        out['review'] = np.sum([v['review'] for v in raw],0).tolist()
        for k in ('infer','choose','train','steps'):
            a = np.concatenate([v[k] for v in raw])
            out[k] = [len(a),int((a>0).sum()),float(a.mean()),*np.percentile(a,[50,95]).tolist()]
        out['mean_normals'] = np.mean([r['counts'] for r in items],0).tolist()
        out['peak'] = max(r['peak'] for r in items)
        out['end'] = max(r['final'] for r in items)
        result[name] = out
    return result


def _score_seed(seed: int, lock: dict, language: dict, exam: tuple) -> tuple:
    data = run.load(seed,lock)
    history = {m:evaluate(seed,m,data[m if m in run.ARMS else 'keep'],language,exam)
               for m in MODES}
    log = {m:dict(meta=ledger(v['games'],exam[-1]),counts=v['counts'],peak=v['peak'],
                  final=v['final']) for m,v in data.items()}
    return history, log, digest(run.DIRECTORY/f'{seed}.json')


def main() -> None:
    exam = exam_data()
    score = partial(_score_seed,lock=run.inputs(),language=env.lang.load(),exam=exam)
    histories, logs, digests = [], [], {}
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context('fork')) as pool:
        for seed,(history,log,checksum) in zip(env.SEEDS,pool.map(score,env.SEEDS),strict=True):
            histories.append(history)
            logs.append(log)
            digests[str(seed)] = checksum
            print(seed,flush=True)
    arrays = {m:{key:np.stack([row[m][0][key] for row in histories])
                 for key in ('hits','old','paid','den')} for m in MODES}
    aux = {m:np.stack([row[m][1] for row in histories]) for m in MODES}
    stats = summarize(arrays)
    stats['diagnostic_fields'] = ['paraphrase','current','later_channel','other_space','oracle','original']
    stats['diagnostics'] = {m:x.mean((0,1)).tolist() for m,x in aux.items()}
    stats['drift'] = {m:max(float(r[m][2]) for r in histories) for m in MODES}
    stats['ledger'] = aggregate(logs)
    stats['games'] = digests
    stats['exams'] = {p.name:digest(p) for p in sorted(env.EXAMS.glob('*.json'))}
    stats['distinct_exam_boards'] = len(exam[-1])
    raw = {f'{m}_{key}':a for m,v in arrays.items() for key,a in v.items()}
    raw.update({f'{m}_aux':x for m,x in aux.items()})
    if ARRAYS.exists():
        with np.load(ARRAYS,allow_pickle=False) as old:
            for k,v in raw.items():
                np.testing.assert_array_equal(v,old[k])
    else:
        with ARRAYS.open('xb') as f:
            np.savez_compressed(f,**raw)
    stats['arrays'] = digest(ARRAYS)
    if OUT.exists():
        require(json.loads(OUT.read_bytes())==stats,'non-reproducible scores')
    else:
        with OUT.open('x') as f:
            json.dump(stats,f,indent=1,allow_nan=False)
    print(stats['gates'])


if __name__ == '__main__':
    main()
