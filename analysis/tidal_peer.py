"""E30 independent receipt checks. No student, Qwen, or scoring routines are called."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from mqr.studies.tidal_arrivals import NEW, PACK
from mqr.studies.tidal_new import RESERVE
from mqr.studies.tidal_words import BLIND, OUT, TRAIN, WORDS


def read(key: str) -> dict:
    return json.loads((OUT / ('tidal_' + key + '.json')).read_bytes())


ALL = WORDS + tuple(sorted(w for g in RESERVE for w in g)) + NEW
OPS = {ALL.index(w): ((0,1), (1,0), (0,0), (1,1))[i % 4] for i,g in
       enumerate(TRAIN + BLIND + RESERVE + PACK) for w in g}


def check_move(history: list, pair: list, chosen: int, answer: int, hit: int) -> int:
    """Infer the guessed color from the two actual prior stones and legal menu."""
    def vote(q: int):
        def dist(i: int):
            x = pair[i]
            return ((x//10-q//10)**2 + (x%10-q%10)**2, x)
        return min(range(2), key=dist)
    votes = [vote(history[-1]), vote(history[-2])]
    assert sum(votes)==1 and int(votes[answer]==chosen)==hit
    return votes.index(chosen)


def lessons(seed: int):
    """Rebuild the public curriculum independently of the learner and hidden-turn code."""
    generator = random.Random(seed)
    queues = [generator.sample(list(g), 16) for g in TRAIN]
    familiar = []
    for step in range(8):
        rows = []
        fresh = [ALL.index(word) for group in queues for word in group[2*step:2*step+2]]
        for key in fresh:
            for initial in (0, 1):
                number = generator.randrange(1, 8) if familiar else 0
                context = generator.choices(familiar, k=number)
                at = generator.randrange(number+1)
                start = initial
                for w in reversed(context[:at]):
                    start = OPS[w].index(start)
                messages = context[:at] + [key] + context[at:]
                end = start
                for k in messages:
                    end = OPS[k][end]
                rows.append(end)
        familiar.extend(k for k in fresh if len(set(OPS[k])) == 2)
        generator.shuffle(rows)
        yield rows


def first_receipts(seed: int, rows: list, which: str) -> int:
    hits = 0
    for game, answers in zip(rows, lessons(seed), strict=True):
        history = game['prefix'].copy()
        for e, answer in zip(game[which], answers, strict=True):
            a, b, action, reply = e[:4]
            correct = e[4] if which == 'issued' else e[5]
            vote = check_move(history, [a,b], action, answer, correct)
            if which == 'issued':
                assert vote == e[5]
            history.extend(([a,b][action], reply))
            hits += correct
    return hits


def grade(frames: list, stream: bool) -> np.ndarray:
    """Both starts. Compare resulting two-element maps, one row per model checkpoint."""
    codes, inv = np.unique(frames, return_inverse=True)
    table = np.array([list(s) for s in codes], np.int8).reshape(len(codes), -1, 2)
    relative, normal = [], []
    for n in (1,2,8,32):
        for paired in (False,True):
            if paired and n < 8:
                continue
            rng = np.random.default_rng((304500 if stream else 303500) + n)
            if stream:
                ids = [ALL.index(w) for w in NEW
                       if not paired or len(set(OPS[ALL.index(w)])) == 2]
                seq = rng.choice(ids, (512,n))
            else:
                ids = np.array([[ALL.index(w) for w in words] for words in RESERVE])
                seq = ids[rng.integers(2 if paired else 4, size=(512,n)),
                          rng.integers(ids.shape[1], size=(512,n))]
            answer = np.tile([0,1], (512,1))
            pred = np.broadcast_to(answer, (len(codes),512,2))
            for k in seq.T:
                expected = np.array([OPS[i] for i in k])
                answer = np.take_along_axis(expected, answer, 1)
                pred = np.take_along_axis(table[:,k,:], pred, 2)
            hits = pred == answer
            if paired:
                relative.append(hits.all(2).mean(1))
            else:
                normal.append(hits.mean((1,2)))
    ok = (np.mean(relative,0)>=.8) & (np.mean(normal,0)>=.8)
    return ok[inv]


def receipts(stream: bool) -> None:
    name = 'stream' if stream else 'query'
    runs = read(name)['arms' if stream else 'runs']
    stats = read(name + '_score')['stats']
    for arm, records in runs.items():
        paths = [s for r in records for s in r['history']]
        passed = grade(paths, stream).reshape(len(records), -1)
        budgets, stable, hits = [], [], []
        for row, ok in zip(records, passed, strict=True):
            fees = [0]
            for j, game in enumerate(row['log' if stream else 'games']):
                table = row['history'][j]
                history = game['prefix'].copy()
                paid = 0
                for entry in game['events' if stream else 'moves']:
                    key, start, a, b, chosen, reply = entry[:6]
                    vote = check_move(history, [a,b], chosen, OPS[key][start], entry[-1])
                    assert vote == int(table[2*key+start])
                    history.extend(([a,b][chosen], reply))
                    hits.append(entry[-1])
                    paid += entry[-2] if stream else 1
                fees.append(fees[-1]+paid)
            budgets.append(fees[-1])
            stable.append(next((cost for i,cost in enumerate(fees) if ok[i:].all()),129 if stream else 97))
        assert stats[arm]['raw']['stable']==stable
        if stream:
            assert budgets == stats[arm]['raw']['paid']
        else:
            assert set(budgets)=={96}
        assert abs(np.mean(hits) - np.mean(stats[arm]['raw']['online'])) < 1.e-14
        print(name, arm, len(set(r['history'][0] for r in records)), 'initial tables',
              'mean paid', np.mean(budgets), 'stable', np.mean(stable), 'hits', sum(hits),
              '/', len(hits), 'passed', passed[:,-1].sum())


def consolidate() -> tuple:
    """Build LoRA row labels from instructor maps and check disjoint string sequences."""
    trained = sorted(ALL.index(w) for g in TRAIN for w in g)
    relative = [k for k in trained if OPS[k][0] != OPS[k][1]]
    labels, groups, seen = [], [], set()

    def append(section: str, words: tuple) -> None:
        assert words not in seen
        seen.add(words)
        for start in (0,1):
            for w in words:
                start = OPS[w][start]
            labels.append(start)
            groups.append(section)

    for key in trained:
        append('fit', (key,))
    for section, depths, seed in [('distill', (2,8), 300172), ('novel', (2,8,32), 300173)]:
        rng = random.Random(seed)
        for n in depths:
            for _ in range(32):
                seq = tuple(rng.choices(relative, k=n))
                while seq in seen:
                    seq = tuple(rng.choices(relative, k=n))
                append(section+str(n), seq)
    for group in RESERVE:
        for w in group:
            append('unseen', (ALL.index(w),))
    return labels, groups


def main() -> None:
    assert len(ALL)==len(set(ALL))==len(OPS)
    a = read('study')['arms']
    assert [s['stages'] for s in a['scalar']]==[s['stages'] for s in a['inject']]
    results = read('score')['summary']
    for mode, rows in a.items():
        count = sum(first_receipts(r['seed'], r['stages'], 'issued') for r in rows)
        assert count / 4096 == results[mode]['online'][0]
        print('A', mode, count, '/', 4096)
    b = read('maps')
    for mode, records in b['record'].items():
        paid = sum(first_receipts(int(seed), r, 'steps') for seed,r in records.items())
        assert paid / 4096 == b['stats'][mode]['online'][0]
        tables = {r[-1]['table'] for r in records.values()}
        assert len(tables)==1
        table = tables.pop()
        keys = [ALL.index(w) for g in RESERVE for w in g]
        count = sum(tuple(map(int,table[2*k:2*k+2]))==OPS[k] for k in keys)
        assert abs(count/len(keys)-b['stats'][mode]['fresh']['exact'][1]) < 1.e-14
        print('B', mode, count, '/',len(keys))
    receipts(False)
    receipts(True)
    e = read('lora')
    assert consolidate() == (e['labels'], e['groups'])
    path = Path.home()/'checkpoints/Qwen3-0.6B/tokenizer.json'
    if path.exists():
        vocab = json.loads(path.read_bytes())['model']['vocab']
        assert [vocab[w] for w in ('White','Black')]==[14075,14417]
    expected = np.array([14075,14417])[e['labels']]
    for mode, row in e['study'].items():
        hits = np.array(row['pred'])==expected
        for group in set(e['groups']):
            scores = hits[np.array(e['groups'])==group]
            assert scores.sum()==row[group]['hits']
            assert scores.reshape(-1,2).all(1).sum()==row[group]['pairs']
        print('E', mode, [row['novel'+str(n)]['pairs'] for n in (2,8,32)])


if __name__ == '__main__':
    main()
