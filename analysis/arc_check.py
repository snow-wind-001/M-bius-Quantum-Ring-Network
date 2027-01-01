"""Independent truth-table, prefix-tree and action audit using saved games, no Qwen calls."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations, product
import json

import numpy as np

from experiments.arc_study import OUT, PATH, schedule, LABEL, EVAL, challenges, features
from experiments.arc_certificate import PATH as CERT
from mqr.go import GoBoard
from mqr.studies.arc_protocol import PROGRAM, REPLY, BITS, LINEAR, FRAME, Lesson, tree, ALL
from mqr.studies.arc_certificate import Certified

TARGET = OUT/'arc_check.json'
TABLES = tuple(tuple((x%2, x//2) for x in p) for p in PROGRAM)
TEST = np.asarray(EVAL)
BASE = np.array([LABEL[k] for k in TEST])


def walk(student, teacher: int, glitch: int = -1) -> tuple:
    while (q := student.next_question()) != -1:
        chosen = student.commit(q, (0, 1))
        student.grade((chosen == REPLY[teacher][q]) != (student.steps == glitch))
    return student.steps, student.best


def audit() -> dict:
    assert set(PROGRAM) == set(permutations(range(4)))
    for matrix in FRAME:
        assert np.array_equal(matrix.T @ matrix, np.eye(3)) and np.linalg.det(matrix) == 1
    for p, x, y in product(LINEAR, range(4), range(4)):
        assert p[x ^ y] == p[x] ^ p[y]
    minimum = []
    for i in ALL:
        for depth in range(1, 9):
            if any(all(i == j or any(REPLY[i][q] != REPLY[j][q] for q in probe) for j in ALL)
                   for probe in combinations(range(8), depth)):
                minimum.append(depth)
                break
    assert set(minimum) == {4}
    basic = Counter()
    point = Counter()
    witnessed = Counter()
    slips = Counter()
    for prior in range(6):
        for i in ALL:
            d, p = walk(Certified(None), i)
            assert p == i
            basic[d] += 1
            d, p = walk(Certified(prior), i)
            assert p == i and (d == 4 or d == 5)
            point[f'{d}_{int(i//4 == prior)}'] += 1
            for glitch in range(d):
                _, q = walk(Certified(prior), i, glitch)
                slips[int(q != i)] += 1
            d, p = walk(Lesson(prior), i)
            witnessed[f'{d}_{int(p == i)}'] += 1
    assert tree(ALL)[0] == 112 and slips[0] == 0
    return dict(depths=minimum, basic=dict(basic), precise=dict(point), single=dict(witnessed), wrong=dict(slips))


def vote(history: list, options: list, color: int) -> int:
    ref = history[-1-color]
    return min(range(2), key=lambda i: ((ref%10-options[i]%10)**2 +
               (ref//10-options[i]//10)**2, options[i]))


def histories(game: dict, answers: list) -> None:
    b = GoBoard(10)
    assert len(game['prefix']) == 32 and len(answers) == len(game['moves']) == 16
    for action in game['prefix']:
        b.play(action)
    for (u, v, a, reply, q, hit, charged), (expect, guess, buy) in zip(game['moves'], answers):
        assert b.is_legal(u) and b.is_legal(v) and u != v and 100 not in (u, v, reply)
        decisions = [vote(b.move_history, [u, v], c) for c in (0,1)]
        assert (decisions[0] != decisions[1] and a == decisions[guess] and charged == buy
                and (decisions[expect] == a) == hit)
        b.play((u,v)[a])
        b.play(reply)
    b.play(100)
    b.play(100)
    assert b.game_over


def apply(index: int, seq: list, state: int, mapping) -> int:
    for k in seq:
        state = TABLES[index][BITS[mapping[k]]][state]
    return state


def semantic(keys: list) -> np.ndarray:
    """Dual-space prediction uses paid prefix rows only."""
    labels = [LABEL[i] for i in keys]
    guess = prior.copy()
    if keys:
        coef = np.linalg.solve(gram[np.ix_(keys, keys)] + .4*np.eye(len(keys)), np.eye(4)[labels]-.25-prior[keys])
        guess += gram[:, keys] @ coef
    y = guess.argmax(1)
    y[keys] = labels
    return y


def job(pack: tuple) -> tuple:
    which, i, record = pack
    sid = (31101 if which == 'A' else 31201)+i
    anchors, tasks = schedule(sid, 0)
    keys = [row[3] for row in tasks]
    pre = semantic([])
    bases = [semantic(anchors+keys[:n]) for n in range(46)]
    fresh = [semantic(anchors+[key]) for key in keys] if which == 'A' else []
    reps = {BITS[LABEL[k]]: k for k in anchors}
    initial = [(apply(0,[k],c,LABEL),apply(0,[k],c,pre),1) for k in anchors for c in range(2)]
    counters = Counter()
    with np.load(OUT/f'arc_{which}_metrics.npz', allow_pickle=False) as stats:
        for world, agents in record.items():
            _, tasks = schedule(sid, int(world))
            for arm, data in agents.items():
                assert data['seed'] == sid
                histories(data['first'], initial)
                counters['games'] += 1
                counters['reject'] += data['first']['rejected']
                storage = []
                finals = stats[f'{world}_{arm}_final'][i]
                n80 = stats[f'{world}_{arm}_n'][i]
                for j, (item, task) in enumerate(zip(data['tasks'], tasks)):
                    target, key = task[2:4]
                    tick = sid*100+j+1
                    older = bases[0] if arm in ('static','fresh') else bases[j]
                    now = bases[0] if arm=='static' else fresh[j] if arm=='fresh' else bases[j+1]
                    index = item['path'][0]
                    elapsed = 0
                    answers, kept = [], set(range(24))
                    expect = np.array(PROGRAM[target])[np.array(BITS)[BASE]]
                    def exam(p, reader):
                        return np.mean(np.array(PROGRAM[p])[np.array(BITS)[reader[TEST]]] == expect)
                    curve = [exam(index, older)]
                    for t, move in enumerate(item['game']['moves'][:8]):
                        q = move[4]
                        x, c = divmod(q if q >= 0 else t, 2)
                        actual = TABLES[target][x][c]
                        answers.append((actual,apply(index,[reps[x]],c,older),int(q >= 0)))
                        if q >= 0:
                            elapsed += 1
                            kept = {p for p in kept if TABLES[p][x][c] == actual}
                            index = item['path'][elapsed]
                            assert index in kept
                            curve.append(exam(index, older))
                    assert elapsed+1 == len(item['path'])
                    if arm not in ('path','trust','static','direct') or (arm == 'direct' and which == 'B'):
                        assert kept == {target}
                    if item['certified']:
                        assert kept == {target}
                    for c in (0,1):
                        answers.append((apply(0,[key],c,LABEL),apply(0,[key],c,older),1))
                    curve.extend([curve[-1], exam(index, now)])
                    assert finals[j] == curve[-1] and n80[j] == next((t for t,v in enumerate(curve) if v>=.8), 11)
                    def blind(seed, count, actual, guess, reader):
                        return [(apply(actual,q,c,LABEL),apply(guess,q,c,reader),0) for c,q in challenges(seed,count)]
                    answers += blind(tick,6,target,index,now)
                    histories(item['game'], answers)
                    counters['games'] += 1
                    counters['reject'] += item['game']['rejected']
                    storage.append((target, index, now.copy()))
                    if 'old' in item:
                        pos = item['old']
                        p, b, reader = storage[pos]
                        assert finals[pos] == np.mean(np.array(PROGRAM[b])[np.array(BITS)[reader[TEST]]] ==
                                                    np.array(PROGRAM[p])[np.array(BITS)[BASE]])
                        histories(item['visit'],blind(sid*100+51+j,16,p,b,reader))
                        counters['revisits'] += 1
                        counters['games'] += 1
                        counters['reject'] += item['visit']['rejected']
    return which, counters


def init(bank):
    global gram, prior
    x, prior = bank
    gram = x @ x.T


def main() -> None:
    counts = {'A': Counter(), 'B': Counter()}
    result = audit()
    with ProcessPoolExecutor(max_workers=3, initializer=init, initargs=(features(),)) as pool:
        for name, path in (('A',PATH), ('B',CERT)):
            for label, counter in pool.map(job, [(name,i,row) for i,row in enumerate(json.loads(path.read_bytes())['runs'])]):
                counts[label].update(counter)
            print(counts[name])
    result['verified'] = counts
    text = json.dumps(result, sort_keys=True)+'\n'
    print(text)
    if TARGET.exists():
        assert text == TARGET.read_text()
    else:
        TARGET.write_text(text)


if __name__ == '__main__':
    main()
