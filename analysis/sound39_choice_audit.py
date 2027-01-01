"""Independent E39B/C receipt and routing audit, without the training or selection code."""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import random

import numpy as np

from mqr.go import GoBoard

DATA = Path(__file__).resolve().parent / 'results'
TIMES = (16, 20, 24, 28, 32, 36, 40, 48)
XY = np.indices((10, 10)).reshape(2, -1)[::-1].T
DIST = np.square(XY[:, None] - XY).sum(2)
FILTER = np.stack([DIST == i for i in range(3)]).astype(float)
FILTER /= FILTER.sum(2, keepdims=True)
KERNEL = np.exp(-DIST / np.array([2., 5., 10., 20.])[:, None, None])


def check(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def close(x, y, why: str) -> None:
    check(np.shape(x) == np.shape(y) and np.allclose(x, y, atol=1.e-9, rtol=0.), why)


def criterion(values: list, stream: bool) -> float:
    """Compute each penalty from pairwise squared differences, without calling std."""
    n = len(values)
    total = math.fsum(values)
    squares = math.fsum((x - y) ** 2 for x, y in itertools.combinations(values, 2))
    sd_sum = math.sqrt(squares / (n - 1)) if n > 1 else 0.
    return total - .5 * sd_sum if stream else (total - sd_sum) / n


def decide(pred: list, bits: list, active: int, fee: float, stream: bool) -> tuple:
    check(len(bits) > 0 and len(pred) in (1, 2), 'missing evidence')
    values = []
    for row in pred:
        check(len(row) == len(bits) and all(0 <= p <= 1 for p in row), 'prediction domain')
        if stream:
            v = [math.log(2 * max(1.e-12, p if answer else 1 - p)) for p, answer in zip(row, bits)]
        else:
            check(len(bits) == 8 and set(row) <= {0, 1}, 'binary monitor')
            v = [.5 if p == answer else -.5 for p, answer in zip(row, bits)]
        values.append(v)
    scores = [criterion(v, stream) for v in values]
    result = active if scores[active] > (1.e-10 if stream else 0.) else -1
    gain = None
    if len(pred) == 2:
        other = 1 - active
        diffs = [x - y for x, y in zip(values[other], values[active])]
        gain = criterion(diffs, stream) - fee
        if gain > 0 and scores[other] > fee:
            result = other
    return result, scores, gain


def proof() -> dict:
    """Exhaust the 4^8 joint binary outcomes by their four sufficient counts."""
    low, pairs, patterns = 1., 1., 0
    for k in range(9):
        val = criterion([.5] * k + [-.5] * (8 - k), False)
        if val > 1.e-13:
            low = min(low, val)
    for u, v, w in itertools.product(range(9), repeat=3):
        z = 8 - u - v - w
        if z < 0:
            continue
        x = [1.] * u + [-1.] * v + [0.] * (w + z)
        margin = criterion(x, False)
        if margin > 1.e-13:
            pairs = min(pairs, margin)
        pred = [[0] * u + [1] * (v + w) + [0] * z, [1] * u + [0] * v + [1] * w + [0] * z]
        decisions = [decide(pred, [1] * 8, 0, fee, False)[0] for fee in (.015, .04)]
        check(decisions[0] == decisions[1], 'B fee counterexample')
        patterns += math.factorial(8) // math.prod(math.factorial(n) for n in (u, v, w, z))
    check(patterns == 65536 and min(low, pairs) > .04, 'incomplete B proof')
    pred = [[.5, .5, .5], [.5, .6, .6]]
    choices = [decide(pred, [1] * 3, 0, fee, True)[0] for fee in (.05, .30)]
    check(choices == [1, -1], 'C example')
    return dict(patterns=patterns, min_positive_single=low, min_positive_paired=pairs,
                stream_example=choices)


def features(board: GoBoard, points: list, field: int) -> np.ndarray:
    """Public four-map features, independently computed on the recorded historical state."""
    s = np.array(board.board, float)
    live = s.copy()
    visited = set()
    for p in np.flatnonzero(s):
        if p not in visited:
            group, libs = board._group_and_liberties(board.board, int(p))
            live[list(group)] *= min(3, len(libs)) / 3
            visited.update(group)
    flow = live
    for _ in range(8):
        flow = live + (s == 0) * (FILTER[1] @ flow)
    a, b, c, d = (KERNEL @ live) / (.75 + KERNEL @ abs(s))
    prior = 1.15 * s + 1.5 * (KERNEL[1] @ s) / (1 + KERNEL[1] @ abs(s))
    maps = np.tanh(np.column_stack((prior, 1.35 * (live + a) + .35 * b,
                                   1.1 * live + .85 * b + .75 * c + .4 * d, 1.3 * flow + .35 * b)))
    return np.column_stack((XY[points] / 4.5 - 1, .9 * FILTER[field, points] @ maps))


def monitor(rows: list, query: tuple) -> tuple:
    questions, bits = [], []
    for r, t in zip(rows, TIMES, strict=True):
        board = GoBoard(10)
        check(len(r['history']) == t and type(r['bit']) is int and r['bit'] in (0, 1), 'monitor')
        for p in r['history'][:t - 4 * query[0]]:
            board.play(p)
        x = features(board, r['points'][:2], query[1])
        questions.append(x[1] - x[0])
        bits.append(r['bit'])
    return np.stack(questions), bits


def branch(seed: int, policy: str, log: dict, queries: list, tests: list, stream: bool) -> tuple:
    """Check the pre-commit speaker, deployed readouts and every observable inactive packet."""
    active, size = 0, 2 if policy == 'two' else 1
    owners = [0] * 6
    archive = np.asarray(log['initial'])
    check(archive.shape == (6, 6) and len(log['rows']) == 8 and len(log['games']) == 18, 'lengths')
    styles = random.Random(f'life39-g/{seed}')
    counts = Counter()
    bills, differences = [], []
    g = 0
    for j, item in enumerate(log['rows']):
        decision = item['decision']
        candidates = 2 if policy in ('two', 'grow') else 1
        alternatives = np.asarray(decision['alternatives'])
        path = np.asarray(item['path'])
        check(alternatives.shape == (candidates, 6) and np.isfinite(alternatives).all()
              and path.shape[1:] == (6,) and np.isfinite(path).all() and not path[0].any(), 'vectors')
        check(active == decision['active'], 'incumbent')
        bits = []
        for style in styles.sample(range(3), 2):
            game = log['games'][g]
            check(not game['review'] and game['style'] == style and len(game['events']) == 8
                  and game['history'][-2:] == [100, 100], 'teaching game')
            board, queue = GoBoard(10), []
            lag, field = queries[j]
            for t, move in enumerate(game['history']):
                if 8 <= t <= 48 and t % 4 == 0:
                    queue = [board.copy()] + queue[:2]
                if t in TIMES:
                    k = TIMES.index(t)
                    e = game['events'][k]
                    a, b = e['ij']
                    check(0 <= a < b < 16 and len(set(e['points'])) == 16, 'pair')
                    pair = [e['points'][a], e['points'][b]]
                    x = features(queue[lag], pair, field)
                    # The last stored path entry is overwritten by the deployed choice.
                    w = path[len(bits)] if len(bits) < len(path) - 1 else alternatives[active]
                    act = int((x[1] - x[0]) @ w > 1.e-12)
                    check(e['act'] == act and pair[act] == move, 'speaker mismatch')
                    buy = e['gain'] >= .035
                    check(e['buy'] is buy and buy == (e['bit'] is not None) ==
                          (e['change'] is not None) == (e['ns'][1] > 0) == (e['ns'][2] > 0),
                          'teacher receipt')
                    if buy:
                        bit = e['bit']
                        check(type(bit) is int and bit in (0, 1), 'invalid bit')
                        if j == 4:
                            check(bit == random.Random(f'null39/{seed + 100000}/{g}/{k}').randrange(2),
                                  'noise receipt')
                        bits.append(bit)
                    else:
                        check([a, b] == [0, 1], 'unpaid pair')
                    counts['actions'] += 1
                board.play(move)
            check(board.game_over, 'game completion')
            g += 1
        check(len(path) == 1 + len(bits) and 1 <= len(bits) <= 16 and
              decision['fits'] == candidates * len(bits), 'teaching bill')
        monitored = not stream and policy in ('one', 'two', 'grow')
        fee = 8 if monitored else 0
        check(decision['fees'] == fee, 'monitor bill')
        bills.append([len(bits), fee])
        counts.update(paid=len(bits), monitor=fee, fits=candidates * len(bits))
        if policy in ('plain', 'solo'):
            check('predictions' not in decision and 'scores' not in decision, 'extra evidence')
            selected = 0 if policy == 'plain' else -1
        else:
            pred = decision['predictions']
            check(len(pred) == candidates, 'shadow count')
            if monitored:
                questions, labels = tests[j]
                check(pred == (alternatives @ questions.T > 1.e-12).astype(int).tolist(),
                      'monitor predictions')
            else:
                labels = bits
                close([p[0] for p in pred], [.5] * candidates, 'first probability')
            prices = (.05, .30) if stream else (.015, .04)
            low, high = [decide(pred, labels, active, price, stream) for price in prices]
            selected, scores, gain = high if size == 1 else low
            close(scores, decision['scores'], 'scores')
            if gain is None:
                check(decision['gain'] is None, 'one candidate')
            else:
                close(gain, decision['gain'], 'gain')
                counts['fee_comparisons'] += 1
                if low[0] != high[0]:
                    differences.append([seed, j + 1, low[0], high[0]])
        before = active
        if selected < 0:
            event = 'separate' if policy == 'solo' else 'freeze'
        elif selected == size:
            check(policy == 'grow' and size == 1, 'unexpected allocation')
            event, active, size = 'grow', selected, 2
        else:
            event = 'reuse' if selected == active else 'wake'
            active = selected
        check((event, selected, size) == (decision['choice'], decision['index'], decision['count']),
              'route mismatch')
        counts[event] += 1
        counts['sleep'] += int(before != active)
        new = np.asarray(item['archive'])
        check(new.shape == (7 + j, 6) and np.isfinite(new).all(), 'archive')
        close(new[-1], alternatives[selected if selected >= 0 else before], 'committed readout')
        close(path[-1], new[-1], 'deployed score')
        for idx, owner in enumerate(owners):
            if selected < 0 or owner != selected:
                close(archive[idx], new[idx], 'inactive or frozen readout changed')
                counts['unchanged'] += 1
        owners.append(selected)
        archive = new
        if j in (2, 7):
            game = log['games'][g]
            check(game['review'] and game['style'] == styles.randrange(3) and
                  game['history'][-2:] == [100, 100], 'review game')
            for t, e in zip(TIMES, game['events'], strict=True):
                check(not e['buy'] and e['change'] is None and e['ns'][2] == 0 and
                      e['bit'] in (0, 1) and e['ij'] == [0, 1] and
                      game['history'][t] == e['points'][e['act']], 'review bill')
                counts['review'] += 1
            g += 1
    check(g == 18 and counts['actions'] == 128 and counts['review'] == 16, 'action total')
    return counts, bills, differences


def audit(partial: bool = False) -> dict:
    """Audit available complete student files, requiring both sets of 18 by default."""
    result = {'proof': proof()}
    routes = json.loads((DATA / 'sound39_text_routes.json').read_bytes())['routes']['qwen']
    expected = set(range(39101, 39119))
    for name, stream in [('life', False), ('stream', True)]:
        modes = ('one', 'two', 'grow') if stream else ('plain', 'solo', 'one', 'two', 'grow')
        files = sorted((DATA / f'sound39_{name}_games').glob('*.json'))
        ids = [int(path.stem) for path in files]
        check(set(ids) <= expected and (partial or ids == sorted(expected)), 'coverage')
        totals = {mode: Counter() for mode in modes}
        bills = {mode: {} for mode in modes}
        differences = {mode: [] for mode in modes}
        for path, seed in zip(files, ids):
            raw = json.loads(path.read_bytes())
            check(raw['seed'] == seed and set(raw['arms']) == set(modes) and
                  ('monitor' in raw) != stream, 'log header')
            r = random.Random(f'life39/{seed}')
            prompts = [list(p) for p in zip(r.sample(range(9), 8), r.sample(range(8), 8))]
            qs = [tuple(routes[a][b]) for a, b in prompts]
            tests = [] if stream else [monitor(rows, q) for rows, q in zip(raw['monitor'], qs, strict=True)]
            init = raw['arms']['one']['initial']
            for mode in modes:
                log = raw['arms'][mode]
                check(log['prompts'] == prompts, 'schedule')
                close(log['initial'], init, 'common initial')
                cnt, bill, diff = branch(seed, mode, log, qs, tests, stream)
                totals[mode].update(cnt)
                bills[mode][str(seed)] = bill
                differences[mode].extend(diff)
        result[name] = dict(seeds=ids, totals=totals, bills=bills, fee_disagreements=differences)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true')
    print(json.dumps(audit(parser.parse_args().partial), allow_nan=False))
