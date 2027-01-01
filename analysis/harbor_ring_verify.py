"""Replay E34 with integer recurrences, Python sets and independently tabulated outcomes."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.harbor_ring_score import load, OUTPUT
from analysis.reef_memory_check import WITNESS
from experiments.harbor_ring_games import games, inputs, digest, stream, SEEDS, PANEL


FILE = OUTPUT.with_name('harbor_ring_verify.json')
ROOM = {}
for side in (0,1):
    for k,point in enumerate(sorted(WITNESS[side:72:2])):
        ROOM[point] = (k//6,(0,1,2,3,6,10)[k%6])
ALL = frozenset(range(17))


def phases(rows: np.ndarray, commute: bool) -> list[list[int]]:
    eligible = []
    for moves in rows.tolist():
        x = [0]*7
        for t,p in enumerate(moves[:72]):
            lane,value = ROOM[p]
            if t%2:
                if not commute:
                    x[lane] *= -1
            else:
                x[lane] += value
        eligible.append([v%17 for v in x])
    return eligible


@lru_cache(maxsize=64000)
def evaluate(pair: tuple, candidates: frozenset, commute: bool, live: int, goal: int) -> int:
    a,b = pair
    oracle = REFERENCE[:,a]-REFERENCE[:,b]+goal
    approx = COMMUTING if commute else REFERENCE
    observed = approx[:,a]*((live>>a)&1)-approx[:,b]*((live>>b)&1)
    r = (oracle-observed)%17
    choices = np.arange(17)
    predict = (((np.array(tuple(candidates))[:,None]+choices)%17)<8).mean(0)>.5
    true = (choices[:,None]+choices)%17<8
    return int((true==predict).sum(1)[r].sum())


def replay(mode: str, owned: int, records: list, scores: list, old: list, cost: list,
           cues: list, shifts: list, courses: list, history: list, encoded: list) -> int:
    live = set(range(6)) if mode in ('full','packed_full') else set()
    worked = set()
    positions = {}
    timing = {}
    cursors = [0]*11
    bill = active = reserve = shadow = 0
    def stage(pair):
        if pair in positions:
            return positions[pair]
        a,b = pair
        u = positions.get((a,6),ALL)
        v = positions.get((b,6),ALL)
        if mode=='reset' or len(u)!=1 or len(v)!=1:
            return ALL
        return frozenset({(min(u)-min(v))%17})

    def evaluate_at(i):
        return evaluate(courses[i],stage(courses[i]),mode=='commute',
                        sum(1<<v for v in live),shifts[i])

    for j,(a,b,q) in enumerate(cues):
        pair = a,b
        i = courses.index(pair)
        if not cursors[i]:
            assert scores[i][0]==evaluate_at(i)
        active += len(live)
        shadow += len(live-worked)*12
        reserve += 4 if 'packed' in mode else (24 if mode=='pool' else 4*len(live))
        valid = a in live and (b in live or b==6)
        x = (q+(encoded[j][a] if a in live else 0)-(encoded[j][b] if b in live else 0))%17
        previous = stage(pair)
        positive = frozenset(d for d in ALL if (x+d)%17<8)
        votes = previous & positive
        choice = len(votes)>len(previous-votes)
        probe = valid and timing.get(pair,0)%8==0
        buy = probe or (valid and 0<len(votes)<len(previous))
        truth = (history[j][a]-history[j][b]+q+shifts[i])%17<8
        timing[pair] = timing.get(pair,0)+int(valid)
        updated = previous
        contradiction = False
        if buy:
            bill += 1
            restricted = positive if truth else ALL-positive
            updated = previous & restricted
            if not updated:
                contradiction = True
                updated = restricted
        positions[pair] = updated
        for node in pair:
            if node<6 and (mode!='three' or len(live)<3):
                live.add(node)
        if b==6:
            if len(updated)==1:
                worked.add(a)
            else:
                worked.discard(a)
        actual = [sum(1<<v for v in updated),choice,buy,probe,choice==truth,contradiction,
                  sum(1<<v for v in live),sum(1<<v for v in worked),x,updated!=previous]
        assert actual==records[j],(mode,j,actual,records[j])
        cursors[i] += 1
        if cursors[i]<=40:
            assert scores[i][cursors[i]]==evaluate_at(i)
        if cursors[i]==40:
            assert old[i][:i+1]==[evaluate_at(k) for k in range(i+1)]
    assert old[-1]==[evaluate_at(k) for k in range(11)]
    peak = 4 if 'packed' in mode else len(live)*4
    assert cost==[12*active,shadow,reserve,peak,active,11,sum(len(z)==1 for z in positions.values())]
    assert bill==owned
    return bill


def main() -> None:
    global REFERENCE, COMMUTING
    data = load()
    meta = json.loads(OUTPUT.with_name('harbor_ring.json').read_bytes())
    hashes = inputs()['digests']
    rows = games(np.random.default_rng(PANEL),1024)
    assert digest((rows,))==hashes[str(PANEL)]
    REFERENCE = np.asarray(phases(rows,False))
    COMMUTING = np.asarray(phases(rows,True))
    count = 0
    for row,seed in enumerate(SEEDS):
        data_tuple = stream(seed)
        assert digest(data_tuple)==hashes[str(seed)]
        x,cues,psi,_,tasks = data_tuple
        truth = phases(x,False)
        plain = phases(x,True)
        assert all(v==[5,5,5,5,5,5,0] for v in plain)
        order = list(map(tuple,tasks.tolist()))
        c = cues.tolist()
        for w in range(2):
            target = [int(psi[a]-psi[b]+8*(w and i in (4,8)))%17 for i,(a,b) in enumerate(order)]
            for k,mode in enumerate(meta['modes']):
                prefix = row,w,k
                items = [data[name][prefix].tolist() for name in ('records','exam','old','cost')]
                paid = int(data['records'][prefix][:,2].sum())
                count += replay(mode,paid,*items,c,target,order,truth,plain if mode=='commute' else truth)
    values = data['exam']
    floats = values/17408.0
    np.testing.assert_array_equal(floats>=.8,values>=13927)
    result = dict(actions=int(data['records'][...,1].size),paid=count,
                  before_and_after=int(values.size),old_tests=int((data['old']>=0).sum()),
                  max_score=int(values.max()),overflow_checks=int((((5*values).astype(np.int32)>=69632)!=(floats>=.8)).sum()),
                  hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),OUTPUT)})
    print(result)
    if FILE.exists():
        assert json.loads(FILE.read_bytes())==result
    else:
        with FILE.open('x') as f:
            json.dump(result,f,indent=2)


if __name__=='__main__':
    main()
