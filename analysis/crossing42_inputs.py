"""Post-hoc audit of E41 input timing and the information in one paid comparison."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.strait41_alias_audit import (
    DATA, EXAM, GAMES, L, R, SEEDS, TIMES, GoBoard, check, curriculum, decisions, estimates, features,
)
from mqr.sayuri import discover_sayuri_paths
from mqr.studies.strait41_tape import encode

ROOT = DATA.parents[1]
OUT = DATA / 'crossing42_inputs.json'
SOURCES = ('game/board.cc', 'game/game_state.cc', 'game/gtp.cc',
           'neural/network.cc', 'neural/encoder.h', 'neural/encoder.cc')


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def recover(history: list) -> tuple:
    """Verify eight board/action planes per endpoint from E41 features alone."""
    x = encode(history).reshape(3, 32, 100)
    b = GoBoard(10)
    states, public, tactical = [b.board], [], []
    for i, move in enumerate(history, 1):
        b.play(move)
        states.append(b.board)
        if len(history)-i in (0, 4, 8):
            check(b.to_play == 1, 'expected black to move')
            public.append(features(b, list(range(100)), 0)[:, 2:].mean(1)/.9)
            tactical.append((np.array(b.area_ownership()) != b.board).sum())
    trace = np.array(states)
    for offset, planes in zip((0, 4, 8), x, strict=True):
        n = len(history)-offset
        if offset:
            prefix = encode(history[:n], direct=True)
            np.testing.assert_array_equal(planes, prefix[0].reshape(32, 100))
        delta = planes[16:24]
        recent = np.arange(n, n-8, -1)
        np.testing.assert_array_equal(np.sign(delta), trace[recent]-trace[recent-1])
        markers = np.zeros((8, 100), bool)
        for j, t in enumerate(recent):
            if history[t-1] < 100:
                markers[j, history[t-1]] = True
        np.testing.assert_array_equal(abs(delta) == 1, markers)
        reconstructed = planes[0] - np.vstack((np.zeros(100), np.cumsum(np.sign(delta[:-1]), axis=0)))
        np.testing.assert_array_equal(reconstructed, trace[recent])
        np.testing.assert_array_equal(planes[24:29], trace[n-np.array([1, 2, 3, 4, 8])])
    return np.stack(public[::-1]), dict(
        captures=int(np.sum(abs(x[0, 16:24]) == .5)), four=int(np.sum(abs(x[0, 6]) == np.float32(4/6))),
        low=int(np.count_nonzero(x[0, 7:9])), mono=int(tactical[-1]),
        stones=int(x[0, 1].sum()), ko=int(x[0, 29].sum()))


def recovery(rows: list) -> tuple:
    """Summaries include only the current board, except captures in the last eight plies."""
    fields, counts = zip(*(recover(row['history']) for row in rows), strict=True)
    groups = {name: [row[name] for row in counts] for name in counts[0]}
    return np.stack(fields), dict(
        entries=len(rows), time_planes=24*len(rows), depths=[sum(len(row['history'])==t for row in rows)
                                                             for t in TIMES],
        totals={k: sum(values) for k, values in groups.items()},
        nonempty={k: sum(v > 0 for v in values) for k, values in groups.items()})


def utilities(x: np.ndarray, bits: np.ndarray) -> dict:
    """[boards,120,3] likelihood scores and counterfactual teacher bits for three meanings."""
    q = .5+.46*np.tanh(3*x)
    marginal = q.mean(axis=-1, keepdims=True)
    mi = (q*np.log(q/marginal) + (1-q)*np.log((1-q)/(1-marginal))).mean(axis=-1)
    # For each possible true meaning, evaluate the mass assigned to it after its actual answer.
    likelihood = np.where(bits, q, 1-q)
    prob = np.where(bits, marginal, 1-marginal)
    gain = np.log(.997*likelihood/prob+.003).mean(axis=-1)
    split = bits.any(axis=-1) & ~bits.all(axis=-1)
    truth = split * (np.log(3.) - 2./3.*np.log(2.))
    check(np.all(gain <= truth+1.e-10), 'log score exceeds exact information')
    return dict(assumed=mi, observed=truth, split=split, log_gain=gain, gap=truth-gain)


def interval(values: np.ndarray, weights: np.ndarray) -> list:
    """Rows are individual boards. Resample openings with all three styles paired."""
    grouped = values.reshape(120, 3, -1).mean(axis=(1, 2))
    low, high = np.quantile(weights @ grouped / 120., [.025, .975])
    return [float(grouped.mean()), float(low), float(high)]


def hypothetical(rows: list, maps: dict) -> dict:
    """One question per menu, correct visible cue, uniform nickname prior, no constraints."""
    points = np.array([r['points'] for r in rows])
    target = np.array([r['ownership'] for r in rows])
    truth = decisions(target, points, True)[0].reshape(3, 3, 360, 120)
    weights = np.random.default_rng(420912).multinomial(120, np.full(120, 1/120.), 2500)
    groups = {}
    for axis, name in enumerate(('time', 'space')):
        scored = {}
        for model, prediction in maps.items():
            all_values = []
            for cue in range(3):
                bits = truth[:,cue] if axis == 0 else truth[cue]
                menu = estimates(prediction, points, axis, cue)
                all_values.append(utilities(menu[:, R]-menu[:, L], bits.transpose(1, 2, 0)))
            scored[model] = {key: np.stack([r[key] for r in all_values], axis=1)
                             for key in all_values[0]}
        groups[name] = {}
        for model, results in scored.items():
            chosen = {}
            for policy in ('uniform', *scored):
                if policy == 'uniform':
                    chosen[policy] = {k: v.mean(axis=2) for k, v in results.items()}
                else:
                    idx = np.argmax(scored[policy]['assumed'].round(10), axis=2)
                    chosen[policy] = {k: v[np.arange(360)[:, None], np.arange(3), idx]
                                      for k, v in results.items()}
            own = chosen[model]
            chosen['own_minus_uniform'] = {k: own[k]-chosen['uniform'][k] for k in own}
            chosen['dense_minus_four'] = {
                k: chosen['dense'][k].astype(float)-chosen['four'][k] for k in own
            }
            groups[name][model] = {k: {q: interval(v, weights) for q, v in measures.items()}
                                   for k, measures in chosen.items()}
        split = scored['four']['split']
        groups[name]['split_available'] = interval(split.any(axis=2), weights)
    return groups


def transactions(scores: dict, locks: dict) -> list:
    """Read only paid E41B bank answers and the public prefixes before each action."""
    rows = []
    for seed in SEEDS:
        path = GAMES / f'{seed}.json'
        check(digest(path) == scores['cases'][str(seed)], 'game log mismatch')
        logged = json.loads(path.read_bytes())
        for k in ('engine', 'weights'):
            check(logged['inputs'][k] == locks[k], k)
        tasks = curriculum(seed)
        for game in logged['arms']['bank']['games']:
            if game['review']:
                continue
            t, _, axis, cue = tasks[game['idx']]
            for depth, e in zip(TIMES, game['events'], strict=True):
                check((e['bit'] is not None) == e['buy'], 'unpaid bit')
                if not e['buy']:
                    continue
                i, j = e['ij']
                check(game['history'][depth] == e['points'][e['ij'][e['act']]], 'decision')
                rows.append(dict(history=game['history'][:depth], points=e['points'], i=i, j=j,
                                 bit=e['bit'], target=t, axis=axis, explicit=cue))
    check(len(rows)==scores['ledger']['bank']['paid'][1], 'payment count')
    return rows


def measured(rows: list, forecasts: dict) -> dict:
    """Force the correct hidden nickname, then optionally substitute the observed Qwen cue."""
    pts = np.array([r['points'] for r in rows])
    i = np.array([r['i'] for r in rows])
    j = np.array([r['j'] for r in rows])
    ids = np.array([int(np.flatnonzero((L==a) & (R==b)).item()) for a,b in zip(i, j, strict=True)])
    y = np.array([r['bit'] for r in rows])
    target = np.array([r['target'] for r in rows])
    decoded = np.array([3*(r['target']//3)+r['explicit'] if not r['axis']
                        else 3*r['explicit']+r['target']%3 for r in rows])
    groups = dict(all=target>=0, level=target<3, change=target>=3, miss=target!=decoded,
                  four=(target>=3)&(target<6), eight=target>=6)
    out = {}
    for model, maps in forecasts.items():
        pred = decisions(maps, pts, False)[0][:, np.arange(len(rows)), ids]
        for name, query in [('true', target), ('cue', decoded)]:
            hits = pred[query, np.arange(len(rows))] == y
            out[model+'_'+name] = {k: [int(hits[m].sum()), int(m.sum())] for k,m in groups.items()}
    return out


def audit() -> dict:
    source = json.loads(EXAM.read_bytes())
    scores = json.loads((DATA/'strait41_alias_score.json').read_bytes())
    c = json.loads((DATA/'strait41_exchange.json').read_bytes())
    archive = DATA/'strait41_alias_maps.npz'
    receipts = DATA/'strait41_exchange_maps.npz'
    check(scores['sources'][EXAM.name]==digest(EXAM) and
          scores['sources'][archive.name]==digest(archive), 'exam or predictions changed')
    check(c['inputs'][receipts.name]==digest(receipts) and
          c['inputs']['strait41_alias_score.json']==digest(DATA/'strait41_alias_score.json'),
          'receipt or score mismatch')
    hashes = {k: digest(ROOT/'.external/Sayuri/src'/k) for k in SOURCES}
    engine, weights = discover_sayuri_paths()
    for key, path in (('engine',engine),('weights',weights)):
        check(digest(path) == source['inputs'][key], key)
        hashes[key] = digest(path)
    with weights.open('rb') as f:
        header = f.read(200).splitlines()
    check(b'Version 5' in header and b'InputChannels 43' in header, 'weights header')
    rows = source['panels']
    paid = transactions(scores, hashes)
    panel, board = recovery(rows)
    original, live = recovery(paid)
    with np.load(archive, allow_pickle=False) as a, np.load(receipts, allow_pickle=False) as b:
        check(a['exam']==digest(EXAM) and b['scores']==digest(DATA/'strait41_alias_score.json'),
              'unexpected cache origin')
        check(a['fit']==b['fit']==digest(DATA/'strait41_fit.json'), 'fit mismatch')
        results = hypothetical(rows, dict(four=panel, dense=a['full']))
        measured_hits = measured(paid, dict(four=original, dense=b['full']))
    return dict(sources=hashes, bank=live, exam=board, first_question=results,
                true_interpretation=measured_hits)


if __name__ == '__main__':
    result = audit()
    if OUT.is_file():
        check(json.loads(OUT.read_bytes()) == result, 'existing audit differs')
    else:
        with OUT.open('x') as file:
            json.dump(result, file, indent=1, allow_nan=False)
    print(OUT.name)
