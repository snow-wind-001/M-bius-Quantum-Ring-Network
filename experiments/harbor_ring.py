"""E34. Query after the end of each history, then reveal only the purchased verdict."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.harbor_ring_games import (
    N, PANEL, RANK, RESULT, ROOT, SEEDS, digest, games, inputs, stream,
)
from mqr.studies.harbor_ring import (
    ALL, ARMS, INCREMENTS, P, REF, History, Student, codebook, single, successes,
)

WORLDS = ('linked','exceptions')
FILE = RESULT.with_name('harbor_ring.npz')
META = RESULT.with_name('harbor_ring.json')
CLOCK = RESULT.with_name('harbor_ring_cost.json')
SIZE = 1024*17
TABLE = codebook(RANK)
FIELDS = ('mask','choice','buy','monitor','hit','reset','live','held','position','gain')
COST = ('steps','shadow','reserved','peak','running','routes','versions')


def teacher(moves: np.ndarray) -> np.ndarray:
    """[game,7] integer targets, computed by counting future white events, no recurrence."""
    ranks = RANK[moves[:,:72]]
    lane = ranks//6
    white = lane[:,1::2]
    black = lane[:,::2]
    charge = np.array(INCREMENTS)[ranks[:,::2]%6]
    matches = np.triu(black[:,:,None]==white[:,None,:]).sum(-1)
    value = charge*(1-2*(matches%2))
    return np.column_stack([(value*(black==k)).sum(1)%17 for k in range(7)])


def offsets(order: np.ndarray, psi: np.ndarray, world: str) -> list:
    target = (psi[order[:,0]]-psi[order[:,1]])%17
    if world=='exceptions':
        target[[4,8]] = (target[[4,8]]+8)%17
    return target.tolist()


def panel() -> tuple:
    rows = games(np.random.default_rng(PANEL),1024)
    assert digest((rows,))==inputs()['digests'][str(PANEL)]
    actual = teacher(rows)
    histograms = {}
    for mode in ('orth','bits','commute'):
        tracker = History(ARMS[dict(orth='full',bits='packed_full',commute='commute')[mode]])
        for k in range(6):
            tracker.enroll(k)
        obs = []
        for line in rows.tolist():
            tracker.read(line,TABLE)
            obs.append([tracker.phase(k) for k in range(7)])
        obs = np.asarray(obs)
        if mode!='commute':
            np.testing.assert_array_equal(obs,actual)
        residual = np.stack((actual,actual-obs),axis=2)
        for a in range(6):
            for b in range(7):
                for x in (0,1):
                    for y in (0,1):
                        delta = (residual[:,a,x]-residual[:,b,y])%17
                        histograms[mode,a,b,x,y] = np.bincount(delta,minlength=P).tolist()
    return histograms,actual


def init(exam: dict) -> None:
    global HIST
    HIST = exam


@lru_cache(maxsize=65536)
def grade(kind: str, pair: tuple, x: int, y: int, mask: int, phase: int) -> int:
    match = successes(mask)
    return sum(n*match[(d+phase)%17] for d,n in enumerate(HIST[kind,*pair,x,y]))


def test(s: Student, pair: tuple, phase: int) -> int:
    bank = s.history
    a,b = pair
    return grade(bank.config.codec,pair,(bank.live>>a)&1,(bank.live>>b)&1,s.start(pair),phase)


def run(name: str, histories: list, cues: list, symbols: np.ndarray, order: list, true: list,
        index: list) -> tuple:
    learner = Student(ARMS[name])
    enc = learner.history
    records = np.empty((N,len(FIELDS)),np.int32)
    curves = np.full((11,41),-1,np.int16)
    old = np.full((12,11),-1,np.int16)
    count = [0]*11
    timing = [0.,0.]
    for j,(moves,query,c) in enumerate(zip(histories,cues,index,strict=True)):
        a,b,q = query
        pair = (a,b)
        assert pair==order[c]
        if count[c]==0:
            curves[c,0] = test(learner,pair,true[c])
        clock = perf_counter()
        enc.read(moves,TABLE,learner.held)
        decision,buy,probe = learner.offer(pair,q)
        timing[0] += perf_counter()-clock
        position = learner.pending[2]
        target = int((symbols[j,a]-symbols[j,b]+q+true[c])%P<8)
        hit = target==decision
        before = learner.start(pair)
        if name!='commute':
            for k in range(6):
                if enc.live & (1<<k):
                    assert enc.phase(k)==symbols[j,k]
        clock = perf_counter()
        reset = learner.settle(bool(hit) if buy else None)
        timing[1] += perf_counter()-clock
        records[j] = (learner.version[pair],decision,buy,probe,hit,reset,enc.live,
                      learner.held,position,before!=learner.version[pair])
        count[c] += 1
        if count[c]<=40:
            curves[c,count[c]] = test(learner,pair,true[c])
            if count[c]==40:
                for u in range(c+1):
                    old[c,u] = test(learner,order[u],true[u])
                assert old[c,c]==curves[c,-1]
    for u in range(11):
        old[11,u] = test(learner,order[u],true[u])
    assert np.all(curves>=0) and len(learner.version)==11
    cost = (enc.steps,enc.shadow,enc.reserved,enc.peak,enc.running,len(learner.version),
            sum(single(v) for v in learner.version.values()))
    return records,curves,old,cost,timing


def person(seed: int) -> list:
    data = stream(seed)
    assert digest(data)==inputs()['digests'][str(seed)]
    rows,cues,psi,primary,tasks = data
    facts = teacher(rows)
    histories = rows.tolist()
    cues = cues.tolist()
    order = list(map(tuple,tasks.tolist()))
    index = [order.index((a,b)) for a,b,_ in cues]
    assert all(primary[j]<0 or primary[j]==i for j,i in enumerate(index))
    return [[run(name,histories,cues,facts,order,offsets(tasks,psi,world),index)
             for name in ARMS] for world in WORLDS]


def sources() -> dict:
    return {str(k.relative_to(ROOT)):sha256(k.read_bytes()).hexdigest() for k in
            (RESULT,Path(__file__),ROOT/'mqr/studies/harbor_ring.py')}


def main() -> None:
    start = perf_counter()
    exam,_ = panel()
    data = []
    with ProcessPoolExecutor(max_workers=2,initializer=init,initargs=(exam,)) as pool:
        for j,x in enumerate(pool.map(person, SEEDS)):
            data.append(x)
            if j%6==5:
                print(j+1,round(perf_counter()-start,2),flush=True)
    result = {}
    for i,key in enumerate(('records','exam','old','cost','timing')):
        result[key] = np.array([[[g[i] for g in w] for w in row] for row in data])
    elapsed = result.pop('timing')
    for u,v in [('grow','packed'),('grow','pool'),('full','packed_full')]:
        for key in ('records','exam','old'):
            np.testing.assert_array_equal(result[key][:,:,list(ARMS).index(u)],result[key][:,:,list(ARMS).index(v)])
    if FILE.exists():
        with np.load(FILE,allow_pickle=False) as old:
            for k,v in result.items():
                np.testing.assert_array_equal(old[k],v)
    else:
        with FILE.open('xb') as f:
            np.savez_compressed(f,**result)
    meta = dict(sources=sources(),digest=sha256(FILE.read_bytes()).hexdigest(),seeds=list(SEEDS),
                modes=list(ARMS),worlds=list(WORLDS),fields=list(FIELDS),cost=list(COST))
    if META.exists():
        assert json.loads(META.read_text())==meta
    else:
        with META.open('x') as f:
            json.dump(meta,f,indent=2)
    if not CLOCK.exists():
        with CLOCK.open('x') as f:
            json.dump(dict(seconds=perf_counter()-start,ms_history_offer_settle=
                           (elapsed.mean(0)*1000).tolist()),f,indent=2)
    print('Elapsed',perf_counter()-start)


if __name__=='__main__':
    main()
