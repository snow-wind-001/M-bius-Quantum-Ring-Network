"""E33. Paired live Go assessments of a bounded shared deployed preference matrix."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from analysis.loom_score import first
from experiments import loom_switch as c
from experiments.loom_shift_encode import FILE as EMBEDDING
from experiments.loom_switch import a
from mqr.studies.prism_guard import ARMS, Codes, Guarded

SEEDS = tuple(range(33101,33133))
WORLDS = ('related','interrupted')
PLAN = c.ROOT/'analysis/prism_guard_plan.md'
DATA = c.OUT/'prism_guard.npz'
META = DATA.with_suffix('.json')
CLOCK = DATA.with_name('prism_guard_cost.json')
FIELDS = ('paid','hits','first','stable','status','rank','gain','accepted','norm','energy',
          'plain_energy','norm_W','aa','bb','active_cosine')
STATUS = ('accept','rank','span','gain')
N = 1024


def environment(seed: int, world: str) -> list:
    """Simulator-side split, with two held-out phrases per slot and subject."""
    source = c.schedule(seed,world)
    by_topic = {}
    for key,_,again,ids in source:
        if not again:
            for j,index in enumerate(ids):
                by_topic.setdefault((j,index),[]).append(key[j])
    assert len(by_topic)==12 and all(len(set(v))==6 for v in by_topic.values())
    out = []
    for key,w,again,ids in source:
        u,v = [by_topic[j,k] for j,k in enumerate(ids)]
        train = (u[u.index(key[0])%4],v[v.index(key[1])%4])
        alternate = [(x,y) for x in u[4:] for y in v[4:]]
        out.append((train,w,again,alternate))
    assert len({t[0] for t in out})==36
    assert not {k for x in out for k in x[0]} & {k for x in out for p in x[3] for k in p}
    return out


def objects() -> tuple:
    channel = c.load()
    with np.load(EMBEDDING,allow_pickle=False) as z:
        codes = Codes(z['x'])
    assert np.array_equal(codes.channel,channel)
    white,_ = a.build()
    return codes,white,a.panel(330033,N) @ white


def masks(logs: list) -> np.ndarray:
    """Compress 32 live action, payment and reward bits without storing private labels."""
    events = [step for game in logs for step in game['steps']]
    assert len(events)==32
    return np.packbits(np.array([[p[2],p[4],p[5]] for p in events],dtype='u1').T,axis=1)


def run(seed: int, stream: list, arm: str) -> tuple:
    codes = a.FEATURE
    student = Guarded(ARMS[arm],codes)
    memory = student.memory
    timing = [0.,0.,0.]
    scores = np.zeros((36,36,2),dtype='u2')
    flips = np.zeros_like(scores)
    stats, fields, curves = [],[],np.zeros((36,33),dtype='u2')
    keys, target, origins = [],[],[]
    saved = {}
    for j,(key,w,old,alternate) in enumerate(stream):
        tic = perf_counter()
        admitted = student.listen(key)
        timing[2] += perf_counter()-tic
        if old:
            assert not admitted
        else:
            assert key not in saved
            saved[key] = len(saved)
        estimates = [student.w.copy()]
        games = [a.one_game(random.Random(seed*1000+2*j+k),student,key,w,set(),16*k,
                            estimates,timing) for k in range(2)]
        stats.append(masks(games))
        if old:
            assert len(estimates)==1
            continue
        index = len(fields)
        teach = a.EXAM @ w > 0.
        accuracy = ((a.EXAM @ np.stack(estimates).T > 0.) == teach[:,None]).sum(0)
        curves[index,:len(accuracy)] = accuracy
        q = accuracy / N
        plan = memory.plan
        assert memory.accepted==len(estimates)-1 and (admitted == bool(memory.accepted))
        meta = student.transfer[-1][1:] if admitted else (0,0)
        old_rows = codes.rows(keys[::5],36)
        cos = float((old_rows @ codes.rows([key],36)[0]).max()) if len(old_rows) else 0.
        fields.append([len(accuracy)-1, int(np.unpackbits(stats[-1][2]).sum()),
                       first(q),first(q,True),STATUS.index(plan.status) if plan else 0,
                       plan.rank if plan else -1,plan.gain if plan else 1.,memory.accepted,
                       memory.step,memory.energy,memory.free_energy,float(np.linalg.norm(memory.W)),
                       *meta,cos])
        # Only the external evaluator sees alternate text pairs, exam boards or the old scores.
        keys.extend([key,*alternate])
        target.append(teach)
        predicted = (memory.read(keys) @ a.EXAM.T > 0.).reshape(-1,5,N)
        origins.append(predicted[-1].copy())
        ok = predicted == np.stack(target)[:,None]
        change = predicted != np.stack(origins)
        for container,bits in ((scores,ok),(flips,change)):
            container[index,:index+1,0] = bits[:,0].sum(1)
            container[index,:index+1,1] = bits[:,1:].sum((1,2))
        assert scores[index,index,0]==accuracy[-1]
    assert student.paid == sum(int(x[0]) for x in fields)
    assert not student.saved and len(student.seen)==36 and len(student.axes)<=12
    return np.array(fields),np.array(stats),curves,scores,flips,np.asarray(timing)


def one(seed: int) -> list:
    result = []
    for world in WORLDS:
        transcript = environment(seed,world)
        result.append([run(seed,transcript,k) for k in ARMS])
    return result


def hashes() -> dict:
    paths = [PLAN,Path(__file__),c.ROOT/'mqr/studies/prism_guard.py',EMBEDDING,
             c.ROOT/'analysis/loom_score.py']
    return {**c.lock(),**{str(p.relative_to(c.ROOT)):sha256(p.read_bytes()).hexdigest()
                         for p in paths}}


def main() -> None:
    start = perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=3,initializer=a.init,initargs=objects()) as pool:
        for index,batch in enumerate(pool.map(one,SEEDS)):
            records.append(batch)
            if index%4==3:
                print(index+1,round(perf_counter()-start,2),flush=True)
    arrays = {}
    for i,k in enumerate(('fields','mask','curves','scores','flips','timing')):
        arrays[k] = np.array([[[arm[i] for arm in world] for world in person] for person in records])
    elapsed = arrays.pop('timing')
    if DATA.exists():
        with np.load(DATA,allow_pickle=False) as previous:
            for name,value in arrays.items():
                np.testing.assert_array_equal(value,previous[name])
    else:
        np.savez_compressed(DATA,**arrays)
    config = dict(hashes=hashes(),digest=sha256(DATA.read_bytes()).hexdigest(),seeds=list(SEEDS),
                  fields=list(FIELDS),arms=list(ARMS),worlds=list(WORLDS),status=list(STATUS))
    if META.exists():
        assert json.loads(META.read_bytes())==config
    else:
        with META.open('x') as f:
            json.dump(config,f,indent=2)
    if not CLOCK.exists():
        with CLOCK.open('x') as f:
            json.dump(dict(ms_offer_settle_switch=(elapsed.mean(0)*1.e3).tolist(),
                           seconds=perf_counter()-start),f,indent=2)
    print('Completed',len(records),perf_counter()-start)


if __name__ == '__main__':
    main()
