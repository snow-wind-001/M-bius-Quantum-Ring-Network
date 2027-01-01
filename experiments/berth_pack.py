"""Replay public E36 feedback through three independent stores without asking the teacher again."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import random
from pathlib import Path

import numpy as np

from experiments import cove_trial as a, cove_session as c
from experiments.cove_shift import teach
from mqr.studies.berth_pack import Audited, Packed, restore
from mqr.studies.cove_shift import Changing
from mqr.studies.cove_student import Student, WIDTH, votes

OUT = a.go.OUT/'berth_pack.json'
FILES = ('mqr/studies/berth_pack.py','analysis/berth_pack_plan.md','experiments/berth_pack.py')
DECK = 370907


def students(mode: str) -> list:
    if mode == 'audit':
        return [Changing(True), Audited(compress=False), Audited()]
    return [Student(mode), Packed(mode, compress=False), Packed(mode)]


def inputs() -> dict:
    files = [*(a.ROOT/name for name in FILES), a.go.OUT/'cove_score.json',
             a.go.OUT/'cove_session_score.json', a.ROOT/'mqr/studies/cove_pack.py']
    return {**c.inputs(), **{str(p.relative_to(a.ROOT)): sha256(p.read_bytes()).hexdigest()
                             for p in files}}


def load(seed: int, paired: bool) -> dict:
    src, table, stamp = ((c.PATH,'cove_session_score',c.inputs()) if paired else
                         (a.PATH,'cove_score',a.manifest()))
    path = src/f'{seed}.json'
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == json.loads((a.go.OUT/f'{table}.json').read_bytes())['files'][str(seed)]
    d = json.loads(raw)
    assert d['seed'] == seed and d['inputs'] == stamp
    return d


def panel() -> tuple:
    r = random.Random(DECK)
    raw, held = [], set()
    for i in range(512):
        b = a.go.prefix(r)
        for _ in range(2*(i % 16)):
            b.play(a.go.menu(b, r, 1)[0])
        held.add(b.position_key())
        raw.append(a.go.raw(b, a.go.menu(b, r, 2), [b.move_history[-j] for j in a.go.LAGS]))
    assert len(held) == 512
    values = np.stack(raw)
    return values, held, {i:votes(values,i).reshape(len(raw),WIDTH).astype(float) for i in range(6)}


def answers(raw: np.ndarray, truth: tuple) -> np.ndarray:
    i, j, s, t, style, ratio = truth
    x = s * raw[:,i] * (1 if i == 3 else 2)
    y = t * raw[:,6+j] / 3
    score = {'board':np.where(x==0,y,x),'time':np.where(y==0,x,y),'mix':x+ratio*y}[style]
    return score > 0


def new_stats(mode: str) -> dict:
    return dict(mode=mode, pages=Counter(), saved=[], paid=0, max_jump=0., max_old=0.,
                new_hits=0, blind=0, archived=0, later=0, later_active=0, later_labels=0,
                later_decisions=0, migrated=0, decisions=0, original_tests=0,
                rechecked=0, resumed=0, differences=0)


def start(trio: list, key: tuple, axis: int, lag: int, st: dict) -> list:
    models = [s.begin(key, axis, lag) for s in trio]
    ref = models[0]
    for cur in models[1:]:
        assert ref.active == cur.active and np.array_equal(ref.source, cur.source)
    st['uses_cold'] = any(isinstance(p,bytes) for p in trio[-1].cache.pages)
    if st['uses_cold']:
        st['later'] += 1
        st['later_active'] += int(ref.active)
    st['migrated'] += int(ref.active)
    return models


def commit(trio: list, runs: list, st: dict, frozen: dict, key: tuple, truth: tuple,
           panel_data: tuple) -> None:
    x, _, patterns = panel_data
    for s in trio:
        s.seal()
    paid = runs[0].n
    assert all(l.n == paid for l in runs)
    st['paid'] += paid
    st['decisions'] += 32
    if st['uses_cold']:
        st['later_labels'] += paid
        st['later_decisions'] += 32
    tag = trio[-1].cache.last
    if tag is not None:
        st['pages'][tag] += 1
    blob = trio[-1].checkpoint()
    st['saved'].append([s.nbytes for s in trio]+[len(blob)])
    del trio[-1]
    rebuilt = restore(blob)
    assert rebuilt.checkpoint() == blob
    trio.append(rebuilt)
    st['resumed'] += 1
    if paid:
        frozen[key] = runs[0].w.copy()
    for old, reference in frozen.items():
        axis = trio[0].index[old][2]
        h = patterns[axis]
        p = np.round(h @ reference,10) > .5
        for actor in trio:
            v = actor.recall(old)
            st['max_old'] = max(st['max_old'], float(np.linalg.norm(reference-v, 1)))
            count = int(np.count_nonzero((np.round(h @ v,10) > .5) != p))
            st['differences'] += count
        st['rechecked'] += len(p)
        if old == key:
            st['new_hits'] += int(np.sum(p == answers(x, truth)))
            st['blind'] += len(p)
        lane, j, _ = rebuilt.index[old]
        pos = rebuilt.lanes[lane].slots[j]
        if pos//6 < len(rebuilt.cache.pages) and type(rebuilt.cache.pages[pos//6]) is bytes:
            st['archived'] += len(p)
    assert st['max_old'] < 1.e-11 and st['differences'] == 0


def settle(runs: list, y: bool, st: dict) -> None:
    sizes = [l.settle(y) for l in runs]
    assert max(sizes) == min(sizes)
    st['max_jump'] = max(st['max_jump'], sizes[0])


def replay(seed: int, mode: str, img: dict, language: dict, panel_data: tuple) -> dict:
    st = new_stats(mode)
    trio = students(mode)
    log = img['students'][mode]['log']
    frozen = {}
    for k, (key, truth) in enumerate(a.schedule(seed)):
        axis, lag = (language[t] for t in key)
        runs = start(trio, key, axis, lag, st)
        assert runs[0].active == log[k]['active']
        for i, event in enumerate(log[k]['moves']):
            if i%16 == 0:
                nonce = seed*1000+2*k+i//16
                r = random.Random(nonce)
                b = a.go.prefix(r)
            assert b.position_key() not in panel_data[1]
            pair = a.go.menu(b,r,2)
            past = [b.move_history[-j] for j in a.go.LAGS]
            actions = [a.step(b,pair,past,lesson,nonce*100+i%16) for lesson in runs]
            assert actions[0] == actions[1] == actions[2]
            play, question = actions[0]
            assert [*pair,play] == event[:3] and (question or [-1,-1]) == event[4:6]
            b.play(play)
            b.play(event[3])
            if question:
                assert event[6] in (0,1)
                settle(runs,bool(event[6]),st)
            else:
                assert event[6] == -1
            if i%16 == 15:
                b.play(100)
                b.play(100)
                assert b.game_over
        assert runs[0].n == log[k]['paid']
        commit(trio,runs,st,frozen,key,truth,panel_data)
    return st


def paired(seed: int, img: dict, panel_data: tuple) -> list:
    modes = ('audit','fresh')
    trios = [students(m) for m in modes]
    stats = [new_stats(m) for m in modes]
    frozen = [{},{}]
    it = iter(img['events'])
    for k, (words,truth) in enumerate(c.b.schedule(seed,'shift')[0]):
        event = next(it)
        assert event['op'] == 'begin' and words == tuple(event['text'])
        key = tuple(enumerate(words))
        axis, lag = (int(np.argmax(event[str(j)])) for j in (0,1))
        host = event['arm']
        runs = [start(trio,key,axis,lag,s) for trio,s in zip(trios,stats)]
        for i in range(32):
            if i%16 == 0:
                nonce = seed*1000+2*k+i//16
                r = random.Random(nonce)
                b = a.go.prefix(r)
            assert b.position_key() not in panel_data[1]
            pair = a.go.menu(b,r,2)
            past = [b.move_history[-j] for j in a.go.LAGS]
            actions = [teach(s,l,b,past,pair,nonce*100+i%16)
                       for s,l in zip(trios[host],runs[host])]
            assert actions[0] == actions[1] == actions[2]
            play, question = actions[0]
            other = [pair[int(l.propose(a.go.raw(b,pair,past))[0])] for l in runs[1-host]]
            assert other[0] == other[1] == other[2]
            if question:
                for l in runs[1-host]:
                    l.request(a.go.raw(b,question,past))
            record = next(it)
            assert record['op'] == 'ask'
            train = record['train']
            assert (play == train['black'] and question == train['probe'] and
                    pair == train['actual'] and other[0] == train['other'] and
                    train['board'] == sha256(bytes(b.move_history)).hexdigest())
            b.play(play)
            b.play(record['white'])
            if question:
                mark = next(it)
                assert mark['op'] == 'mark'
                for lessons,st in zip(runs,stats):
                    settle(lessons,mark['correct'],st)
            if i%16 == 15:
                b.play(100)
                b.play(100)
                assert b.game_over
        finish = next(it)
        assert finish['op'] == 'seal'
        for j in (0,1):
            commit(trios[j],runs[j],stats[j],frozen[j],key,truth,panel_data)
            assert finish['storage'][j] == trios[j][0].nbytes
        for i in range(32):
            e = next(it)
            assert e['op'] == 'test'
            rec = e['exam']
            r = random.Random(f'blind36/{seed}/{k+1}/{i}')
            for _ in range(100):
                b = a.go.prefix(r)
                for _ in range(2*r.randrange(16)):
                    b.play(a.go.menu(b,r,1)[0])
                if rec['board'] == sha256(bytes(b.move_history)).hexdigest():
                    break
            else:
                raise ValueError('Invalid public evaluation position')
            pair = a.go.menu(b,r,2)
            assert pair == rec['pair']
            x = a.go.raw(b,pair,[b.move_history[-j] for j in a.go.LAGS])[None]
            for j in (0,1):
                assert all(s.judge(key,x)[0] == rec['predictions'][j] for s in trios[j])
                stats[j]['original_tests'] += 1
            assert next(it)['op'] == 'mark'
        assert next(it)['op'] == 'finish'
    assert next(it,None) is None
    return stats


def aggregate(rows: list) -> dict:
    totals = {k:sum(r[k] for r in rows) for k in (
        'paid','new_hits','blind','archived','later','later_active','later_labels',
        'later_decisions','migrated','decisions','original_tests','rechecked','resumed','differences')}
    peak = max(r['max_old'] for r in rows)
    pages = dict(sum((r['pages'] for r in rows),Counter()))
    a = np.array([r['saved'] for r in rows])
    return dict(**totals,peak=peak,pages=pages,
                last=a[:,-1].mean(0).tolist(),cumulative=a.sum(1).mean(0).tolist(),
                largest=a.max((0,1)).tolist(),
                pass_baseline=int(((a[:,-1,2]<a[:,-1,0]) & (a[:,:,2].sum(1)<a[:,:,0].sum(1))).sum()),
                count=len(rows))


def main() -> None:
    lock = inputs()
    data = panel()
    lang = a.language_bank()
    groups = {'a_'+m:[] for m in a.ARMS}
    groups.update(c_audit=[], c_fresh=[])
    for seed in a.SEEDS:
        img = load(seed, False)
        for mode in a.ARMS:
            groups['a_'+mode].append(replay(seed,mode,img,lang,data))
        print(seed,flush=True)
    for seed in c.SEEDS:
        for row in paired(seed, load(seed,True),data):
            groups['c_'+row['mode']].append(row)
        print(seed,flush=True)
    assert lock == inputs()
    summary = {name:aggregate(rows) for name,rows in groups.items()}
    for key,item in summary.items():
        print(key,item)
    result = dict(inputs=lock,groups=groups,summary=summary)
    if OUT.exists():
        assert result == json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(result,f,indent=1,allow_nan=False)


if __name__ == '__main__':
    main()
