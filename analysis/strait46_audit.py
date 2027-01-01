"""E46. Independent receipt replay, source weighting and second-answer reachability."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import time

import numpy as np

from analysis import soundings45_fusion_audit as old
from analysis.soundings45_fusion_audit import (
    DATA, L, N, PASS, R, TIMES, axes, board, check, decisions, digest, estimates, likelihood,
    near, normalize, picks, publish, recognize, signed,
)

LOGS = DATA/'strait46_games'
OUT = DATA/'strait46_audit.json'
REPORT = DATA/'strait46_stream.json'
PHRASES = DATA.parents[1]/'experiments/strait46_words.py'
SEEDS = range(46101, 46119)
MODES = ('switch', 'fixed', 'reset', 'blend', 'shuffle')
POWER = ('switch', 'shuffle')
STAGES = ('initial', 'stable', 'stable', 'change', 'recovery', 'change',
          'recovery', 'novel', 'wording')
REVIEW = (0, 1, 2, 3, 6, 9, 12, 15, 18)
SPLIT = np.array([.60, .25, .15])


def panel(keys: dict) -> tuple:
    """Independently reconstruct signed answers and the menu from saved raw maps."""
    for name, fingerprint in keys.items():
        if name not in ('engine', 'weights'):
            path = (DATA.parents[1] if '/' in name else DATA)/name
            check(digest(path) == fingerprint, 'changed '+name)
    meta = json.loads((DATA/'strait46_panel_score.json').read_bytes())
    raw, archive = DATA/'strait46_panel.json', DATA/'strait46_panel.npz'
    check(meta['sources'][raw.name] == digest(raw) and meta['arrays'] == digest(archive),
          'changed exam')
    obj = json.loads(raw.read_bytes())
    check(all(obj['inputs'][k] == keys[k] for k in ('engine', 'weights')), 'teacher mismatch')
    rows = obj['panels']
    a, b, _ = old.replay(rows, range(12480, 12600))
    check((len(a), len(b), len(a | b)) == (120, 1050, 1155), 'exam identity')
    pts = np.asarray([r['points'] for r in rows])
    labels = np.asarray([r['ownership'] for r in rows])
    with np.load(archive, allow_pickle=False) as z:
        raw_more = z['online_more_scores']
        x = np.stack([estimates(raw_more, pts, 0, j) for j in range(3)], -1).reshape(360, 16, 9)
        near(x, z['x'].transpose(1, 2, 0), 'exam grid')
    delta = (x[:, R]-x[:, L]).reshape(N, 9)
    tie = (pts[:, R] < pts[:, L]).ravel()
    answers = {}
    for y in (1, -1):
        answers[y] = decisions(y*labels, pts, True)[0].reshape(9, N)
        correct = (picks(y*delta.T, tie) == answers[y]).sum(1)
        check(correct.tolist() == meta['summary']['by_sign'][str(y)]['correct'], 'column score')
    check(not (answers[1] == answers[-1]).any(), 'unexpected teacher tie')
    return a | b, delta, tie, answers


def schedule(seed: int) -> list:
    """Read the frozen phrase literal without importing the generator or the learner."""
    nodes = ast.parse(PHRASES.read_text()).body
    phrases, = [ast.literal_eval(n.value) for n in nodes if isinstance(n, ast.Assign)
                and getattr(n.targets[0], 'id', None) == 'PHRASES']
    scores = json.loads((DATA/'strait46_words.json').read_bytes())['scores']
    check(set(scores) == {s for row in phrases for s in row} and len(scores) == 18,
          'missing paraphrase')
    bases = old.schedule(seed)
    names = ('青', '橙', '紫')
    rng = random.Random(f'strait46/{seed}')
    turn = rng.choice((-1, 1))
    out = []
    for stage, group in enumerate((0, 0, 1, 0, 1, 1, 0, 2, 2)):
        shift = {3: turn, 5: -turn}.get(stage, 0)
        for i in rng.sample(range(3), 3):
            j, _, key, word, logits = bases[3*group+i]
            if stage == 8:
                word = phrases[(seed-SEEDS.start) % 6][j % 3]
                logits = np.array(scores[word])
            name = names[(names.index(key)+shift) % 3]
            out.append((j, rng.choice((-1, 1)), name, word, logits))
    return out


def sources(mode: str, previous: list, zone: np.ndarray | None, logits: np.ndarray) -> tuple:
    """Three time priors, one scope distribution and fixed route masses."""
    check(mode in MODES, 'unknown mode')
    t = np.full((3, 3), 1./3)
    s = normalize(np.exp(logits-logits.max()))
    if mode == 'reset':
        return t, s, np.array([0., 0., 1.])
    if zone is not None:
        s = .95*zone + .05*s
    if previous:
        t[0] = .95*previous[-1]+.05/3
        if len(previous) > 1:
            t[1] = .95*np.mean(previous[:-1], axis=0)+.05/3
    if mode == 'shuffle':
        t = t[:, [2, 0, 1]]
    return t, s, (np.array([1., 0., 0.]) if mode == 'fixed' else SPLIT.copy())


def infer(src: tuple, cards: list, power: bool) -> tuple:
    """Return the [18] posterior and its joint [3,18] mass by source."""
    clocks, scope, prior = src
    prior_state = np.kron([.5, .5], (clocks[:, :, None]*scope).reshape(3, 9))
    if cards:
        prior_state *= likelihood(np.asarray(cards)).prod(axis=0)
    mass = prior_state*prior[:, None]
    if power:
        mass *= prior_state.sum(1, keepdims=True)
    joint = normalize(mass)
    return joint.sum(0), joint


def next_states(joint: np.ndarray, response: np.ndarray, power: bool) -> np.ndarray:
    """Hypothetical [questions,18] posteriors from response likelihoods for one bit."""
    p = joint.sum(0)
    if power:
        repeated = (response@joint.T)/np.where(joint.sum(1) > 0., joint.sum(1), 1.)
        bases = repeated@joint
    else:
        bases = p
    u = response*bases
    return u/u.sum(1, keepdims=True)


def aligned_prices(d: np.ndarray, joint: np.ndarray, tie: np.ndarray,
                   power: bool) -> tuple:
    """Price a question by actions after the actual rule, keeping today's label law."""
    p = joint.sum(0)
    q = likelihood(d)
    avg = q@p
    info = (q*np.log(q/avg[:, None])+(1.-q)*np.log((1.-q)/(1.-avg[:, None])))@p
    value = .02*np.maximum(0., info)
    old_action = picks(d@signed(p), tie)
    paths = []
    for response in (1.-q, q):
        candidate = next_states(joint, response, power)
        paths.append(candidate)
        action = picks(signed(candidate)@d.T, tie)
        weighted = (response*p)@(2*q-1.).T
        improvement = (action.astype(float)-old_action)*weighted
        np.fill_diagonal(improvement, 0.)
        value += improvement.sum(1)/(len(d)-1)
    return value, np.stack(paths)


def wins(p: np.ndarray, t: int) -> np.ndarray:
    """True if and only if t is the unique most likely time, with tolerance."""
    values = p.reshape(*p.shape[:-1], 2, 3, 3).sum((-3, -1))
    return values[..., t] > np.delete(values, t, axis=-1).max(-1)+1.e-10


def outcome(paths: np.ndarray, selected: int, answer: int, t: int) -> str:
    """Decompose identification failures on the actual second menu, without more labels."""
    possible = wins(paths, t)
    if possible[answer, selected]:
        return 'right'
    if possible[:, selected].any():
        return 'reply'
    return 'selection' if possible.any() else 'unreachable'


def source_tally(clocks: np.ndarray, route: np.ndarray, t: int) -> Counter:
    """After-the-fact source diagnostics. Only time accuracy is used here."""
    recent_error = bool(clocks[0, t] <= np.delete(clocks[0], t).max()+1.e-10)
    peak = route.max()-route <= 1.e-10
    wrong = bool(clocks[peak, t].max() < clocks[:, t].max()-1.e-10)
    return Counter(courses=1, recent_wrong=int(recent_error),
                   recent_wrong_majority=int(recent_error and route[0] > .5+1.e-10),
                   recent_below_start=int(route[0] < .60-1.e-10),
                   recent_mass=float(route[0]), tied=int(peak.sum() > 1),
                   poor_source=int(wrong))


def moves(game: dict, j: int, power: bool, src: tuple | None, review: np.ndarray | None,
          tally: Counter, pricing: dict, extra: Counter) -> tuple:
    """Reproduce the pre-answer action and price, then use only the purchased answer."""
    cards, paths, routes = [], [], []
    if review is None:
        p, joint = infer(src, [], power)
        paths.append(p)
        routes.append(joint.sum(1))
    for k, e in enumerate(game['events']):
        x, points = np.asarray(e['x']), np.asarray(e['points'])
        check(x.shape == (16, 9) and np.abs(x).max() <= 2.+1.e-12, 'bad menu')
        d, tie = x[R]-x[L], points[R] < points[L]
        fee = review is None and k < 4 and (k < 2 or round(float(p.max()), 12) < .8)
        a, gain = 0, 0.
        if fee:
            check(len(cards) == k, 'restarted charging')
            prices = old.prices(d, p, tie)
            a = int(prices.round(10).argmax())
            gain = prices[a]
            aligned, candidates = aligned_prices(d, joint, tie, power)
            b = int(aligned.round(10).argmax())
            if not power or k == 0:
                near(prices, aligned, 'unexplained price mismatch')
            counts = pricing[k]
            counts['n'] += 1
            counts['different'] += int(a != b)
            counts['changed_action'] += int(a != b and
                (L[a], R[a])[int(picks(d[a]@signed(p), tie[a]))]
                != (L[b], R[b])[int(picks(d[b]@signed(p), tie[b]))])
            counts['model_loss'] += float(aligned[b]-aligned[a])
            counts['max_loss'] = max(counts['max_loss'], float(aligned[b]-aligned[a]))
        weights = signed(p) if review is None else review
        act = int(picks(d[a]@weights, tie[a]))
        check(e['ij'] == [L[a], R[a]] and e['buy'] is fee and e['act'] == act
              and game['history'][TIMES[k]] == points[(L[a], R[a])[act]], 'commitment')
        near(e['gain'], gain, 'price')
        calls = 1+int(j >= 3) if fee or review is not None else 0
        check(e['calls'] == calls and (e['bit'] in (0, 1) if calls else e['bit'] is None),
              'missing or spurious feedback')
        tally['calls'] += calls
        if not fee:
            check(e['change'] is None, 'unpaid parameter update')
            if review is not None:
                tally['review'] += 1
                tally['review_correct'] += int(act == e['bit'])
            else:
                tally['skipped'] += 1
            continue
        cards.append((2*e['bit']-1)*d[a])
        new, joint = infer(src, cards, power)
        near(new, candidates[e['bit'], a], 'hypothetical posterior')
        ordinary, _ = infer(src, cards, False)
        step = np.linalg.norm(new-p)
        near(e['change'], [step, 1., 0], 'charged update')
        tally['paid'] += 1
        tally['nonzero'] += int(step > 1.e-12)
        tally['paid_correct'] += int(act == e['bit'])
        counts['posterior_gap'] += float(np.abs(new-ordinary).sum()/2)
        counts['won'] += int(wins(new, j//3) and not wins(ordinary, j//3))
        counts['lost'] += int(wins(ordinary, j//3) and not wins(new, j//3))
        if k == 0:
            old.check_bound(paths[0], new, 1)
            near(joint.sum(1), routes[0], 'single reply changed the route')
        if k == 1:
            extra[outcome(candidates, a, e['bit'], j//3)] += 1
            a1, a2 = .94*np.tanh(6*np.asarray(cards))
            evidence = (1.+a1*a2).reshape(3, 3)@src[1]
            ratio = src[0]@evidence
            route = normalize(src[2]*ratio**(1+int(power)))
            near(joint.sum(1), route, 'two-reply route identity')
            cond = normalize(evidence * ((src[2]*ratio**int(power))@src[0]))
            near(axes(new)[0], cond, 'two-reply time identity')
            best = bool(evidence[j//3] > np.delete(evidence, j//3).max()+1.e-10)
            extra['evidence_won'] += int(best)
            extra['evidence_won_clock_lost'] += int(best and not wins(new, j//3))
        paths.append(new)
        routes.append(joint.sum(1))
        p = new
    return np.asarray(paths), np.asarray(routes), cards


def inspect(seed: int, mode: str, record: dict, cases: tuple, cache: dict, pricing: dict,
            diagnostics: dict, source_stats: dict) -> tuple:
    """Replay an entire classroom with ordinary tables, then check every sealed action."""
    held, delta, tie, labels = cases
    tasks = schedule(seed)
    rng = random.Random(f'strait46/style/{seed}')
    games, lessons = record['games'], record['lessons']
    check(len(games) == 36 and len(lessons) == 27, 'incomplete stream')
    tally, n = Counter(), 0
    err, peak = 0., 0
    clocks, zones, packets, previous_truth = defaultdict(list), {}, [], {}
    array = dict(hits=np.zeros((27, 5, 120), np.uint16), old=np.zeros((27, 27, 120), np.uint16),
                 paid=np.zeros(27, int), credit=np.zeros((27, 5, 4), bool), wrong=np.zeros(27, bool),
                 routes=np.zeros((27, 5, 3)))
    retained = []

    def game(i: int, review: bool) -> dict:
        nonlocal n
        g = games[n]
        check(g['review'] is review and g['idx'] == i and g['style'] == rng.randrange(3), 'order')
        board(seed, n, g, held, cache)
        n += 1
        tally['moves'] += len(g['history'])
        tally['games'] += 1
        tally['actions'] += len(g['events'])
        return g

    for i, (j, sign, name, phrase, logits) in enumerate(tasks):
        t, s = divmod(j, 3)
        stage = STAGES[i//3]
        src = sources(mode, clocks[name], zones.get(phrase), logits)
        diag = diagnostics[stage]
        if name in previous_truth:
            check((previous_truth[name] != t) == (stage in ('change', 'recovery')),
                  'wrong shift condition')
        previous_truth[name] = t
        path, routes, cards = moves(game(i, False), j, mode in POWER, src, None, tally, pricing, diag)
        h = len(cards)
        weights = signed(path)
        end = weights[-1]
        hidx = np.minimum(np.arange(5), h)
        peak = max(peak, 1104*(i//6+1)+144+72*h+48)
        clock, zone, _ = axes(path[-1])
        clocks[name].append(clock)
        zones[phrase] = zone
        choices = [z for z in cards if z@end > 2.e-9]
        anchor = min(choices, key=lambda z: round(float(z@end), 10)) if choices else np.zeros(9)
        margin = float(anchor@end)
        tally['anchors'] += int(bool(choices))
        row = lessons[i]
        check(2 <= h <= 4 and row['paid'] == h, 'lesson bill')
        for key, val in dict(start=path[0], post=path[-1], routes=routes, weights=end, margin=margin).items():
            err = max(err, near(row[key], val, key))
        packets.append(np.r_[end, clock[:2], zone[:2], anchor, margin])
        recall, loss = publish(packets)
        retained.append(recall)
        err = max(err, loss)
        if i%3 == 2:
            idx = REVIEW[i//3]
            moves(game(idx, True), tasks[idx][0], False, None, recall[idx], tally, pricing, diag)
        credit = np.array([recognize(v, j, sign) for v in path])
        counts = (picks(weights@delta.T, tie) == labels[sign][j]).reshape(len(weights), 120, 360).sum(2)
        correct = counts.sum(1)
        array['hits'][i] = counts[hidx]
        array['credit'][i] = credit[hidx]
        array['routes'][i] = routes[hidx]
        array['paid'][i] = h
        array['wrong'][i] = int(logits.argmax()) != s
        diag['n'] += 1
        diag['bought'] += h
        diag['time_open'] += int(credit[0, 0])
        diag['time_end'] += int(credit[-1, 0])
        diag['region_2'] += int(credit[2, 1])
        diag['joint_2'] += int(credit[2, 3])
        diag['joint_end'] += int(credit[-1, 3])
        diag['passed_end'] += int(correct[-1] >= PASS)
        diag['passed_2'] += int(correct[2] >= PASS)
        single = picks(sign*delta[:, j], tie) == labels[sign][j]
        diag['intrinsic_easy'] += int(single.sum() >= PASS)
        diag['joint_right_failed'] += int(credit[-1, 3] and correct[-1] < PASS)
        diag['joint_wrong_passed'] += int(not credit[-1, 3] and correct[-1] >= PASS)
        if stage != 'initial' and mode != 'reset':
            for key, r in [('2', routes[2]), ('end', routes[-1])]:
                source_stats[stage+'_'+key].update(source_tally(src[0], r, t))

    check(peak == record['peak'] and record['end'] == 5544 and record['checks'] == 90
          and 0. <= record['worst'] < 1.e-10, 'archive size or checks')
    for i, (j, sign, *_) in enumerate(tasks):
        weights = np.stack([v[i] for v in retained[i:]])
        after = picks(weights@delta.T, tie)
        check(np.all(after == picks(delta@packets[i][:9], tie)), 'old action drift')
        array['old'][i:, i] = (after == labels[sign][j]).reshape(27-i, 120, 360).sum(2)
        check(np.all(array['old'][i:, i] == array['hits'][i, -1]), 'old score drift')
    return array, tally, err, peak


def compare(report: dict, data: dict, counts: dict, errors: dict, peaks: dict, signatures: dict) -> int:
    """Check student-by-opening arrays, bills, totals and published acceptance rules."""
    check(report['arrays'] == digest(REPORT.with_suffix('.npz')), 'changed scoring archive')
    check(all(digest(Path(k)) == v for k, v in report['sources'].items()), 'changed inputs')
    check(signatures.items() <= {Path(k).name: v for k, v in report['sources'].items()}.items(),
          'missing records')
    items = 0
    with np.load(REPORT.with_suffix('.npz'), allow_pickle=False) as arrays:
        for mode, rows in data.items():
            for key in rows[0]:
                a, b = arrays[f'{mode}_{key}'], np.stack([r[key] for r in rows])
                if key == 'routes':
                    errors[mode] = max(errors[mode], near(a, b, key))
                else:
                    np.testing.assert_array_equal(a, b)
                items += b.size
            l, tally = report['ledger'][mode], counts[mode]
            check(tally['review'] == 1296 and tally['actions'] == 5184 and tally['games'] == 648,
                  'wrong game count')
            check(l['max_drop'] == 0 and l['peak'] == peaks[mode] and l['last'] == 5544
                  and l['checks'] == 18*90, 'retention')
            for key in ('games', 'moves', 'calls', 'actions', 'nonzero'):
                check(l[key] == tally[key], key)
            for key in ('paid', 'review'):
                check(l[key] == [tally[key+'_correct'], tally[key]], key)
    return items


def summarize(prices: dict, groups: dict, sources_by_group: dict) -> dict:
    """Do not drop unreachable or ambiguous cases from any diagnostic denominator."""
    for diag in groups.values():
        check(sum(diag[k] for k in ('right', 'reply', 'unreachable', 'selection')) == diag['n'],
              'second answer accounting')
    rows = {}
    for k, item in prices.items():
        rows[str(k+1)] = dict(item, mean_loss=item['model_loss']/item['n'],
                              mean_distance=item['posterior_gap']/item['n'])
    return dict(pricing=rows, groups=dict(groups), source=dict(sources_by_group))


def population(rows: list, users: np.ndarray, openings: np.ndarray) -> dict:
    """Apply paired opening counts before rethresholding, then pool sampled learners."""
    scores = np.stack([r['hits'] for r in rows]).reshape(-1, 120).astype(float)
    cost = np.stack([r['paid'] for r in rows])
    groups = dict(all=list(range(27)), change=[9, 10, 11, 15, 16, 17],
                  stable=list(range(3, 9)), novel=[21, 22, 23])
    out = {g: np.zeros((len(users), 4), dtype=np.int64) for g in groups}
    for i in range(0, len(users), 48):
        sl = slice(i, i+48)
        hits = (openings[sl]@scores.T).astype(np.int64).reshape(-1, len(rows), 27, 5)
        met = hits >= PASS
        lasting = 5-np.cumprod(met[..., ::-1], axis=-1).sum(-1)
        for g, pos in groups.items():
            for k, x in enumerate((np.broadcast_to(cost, lasting.shape), lasting,
                                   hits[..., -1], met[..., -1])):
                out[g][sl, k] = (x[:, :, pos].sum(2)*users[sl]).sum(1)
    return out


def criteria(report: dict, data: dict) -> dict:
    """Rebuild the eight preregistered checks with whole-person and whole-opening draws."""
    check(report['seed'] == 380013 and report['draws'] == 2500, 'resampling protocol')
    rng = np.random.default_rng(380013)
    def draw(n: int) -> np.ndarray:
        return np.vstack([np.ones(n, int), rng.multinomial(n, np.full(n, 1./n), 2500)])

    users, openings = draw(18), draw(120).astype(float)
    blocks = {m: population(data[m], users, openings) for m in ('switch', 'fixed', 'reset', 'blend')}
    targets = (('change', 'fixed', 'change', 108), ('change', 'fixed', 'stable', 108),
               ('change', 'fixed', 'all', 486), ('transfer', 'reset', 'all', 486),
               ('transfer', 'reset', 'novel', 54), ('power', 'blend', 'change', 108))
    diffs = defaultdict(dict)
    for key, opponent, stage, count in targets:
        d = blocks['switch'][stage]-blocks[opponent][stage]
        line = diffs[key][stage] = {}
        for i, name in enumerate(('cost', 'stable', 'end', 'held')):
            line[name] = old.interval(d[:, i], count*(N if name == 'end' else 1))
            near(line[name], report['difference'][key][stage][name], key+' '+stage+' '+name)
    change, transfer = diffs['change'], diffs['transfer']
    gates = dict(faster_shift=change['change']['stable'][2] < 0., cheaper=transfer['all']['cost'][2] < 0.,
                 faster_novel=transfer['novel']['stable'][2] < 0., score=transfer['novel']['end'][1] > -.01,
                 held=transfer['novel']['held'][1] >= -.05, old=True,
                 stable=change['stable']['held'][1] >= -.05, premium=change['all']['cost'][2] <= .25)
    check(gates == report['gates'] and all(gates.values()) == report['passed'], 'acceptance mismatch')
    return dict(gates=gates, contrasts=diffs)


def run(wait: int = 0, first: bool = False) -> dict:
    """Replay immutable logs as they become available. The preview never writes a report."""
    finish = time.monotonic()+wait
    def load(path: Path) -> dict:
        while not path.exists() and time.monotonic() < finish:
            time.sleep(6.)
        return json.loads(path.read_bytes())

    keys = load(LOGS/'46101_switch.json')['inputs']
    cases = panel(keys)
    data = {m: [] for m in MODES}
    counts = {m: Counter() for m in MODES}
    prices, groups, sources_by_group = ({m: defaultdict(Counter) for m in MODES} for _ in range(3))
    errors = dict.fromkeys(MODES, 0.)
    peaks = dict.fromkeys(MODES, 0)
    signatures = {}
    for seed in SEEDS:
        cache = {}
        for m in MODES:
            path = LOGS/f'{seed}_{m}.json'
            obj = load(path)
            signatures[path.name] = digest(path)
            check(obj['seed'] == seed and obj['mode'] == m and obj['inputs'] == keys, 'input drift')
            arrays, ledger, err, peak = inspect(seed, m, obj['record'], cases, cache,
                                                prices[m], groups[m], sources_by_group[m])
            counts[m].update(ledger)
            errors[m] = max(errors[m], err)
            peaks[m] = max(peaks[m], peak)
            data[m].append(arrays)
        print('Replayed', seed, flush=True)
        if first:
            return dict(preview=counts, errors=errors)

    report = load(REPORT)
    items = compare(report, data, counts, errors, peaks, signatures)
    info = {mode: summarize(prices[mode], groups[mode], sources_by_group[mode]) for mode in MODES}
    for d in info.values():
        check(sum(r['n'] for r in d['groups'].values()) == 486, 'course count')
    check(all(signatures[f.name] == digest(f) for f in LOGS.glob('*.json')), 'changed transcripts')
    return dict(input_sha256=digest(REPORT), arrays_sha256=digest(REPORT.with_suffix('.npz')),
                source_sha256=digest(Path(__file__)), records=len(signatures), verified_values=items,
                recall_decisions=18*5*27*28//2*N, postseal_changes=0,
                tally=counts, peak_error=errors, diagnostics=info, acceptance=criteria(report, data))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait', type=int, default=0)
    cli.add_argument('--first', action='store_true')
    args = cli.parse_args()
    stats = run(args.wait, args.first)
    if args.first:
        print(stats)
    else:
        if OUT.exists():
            check(stats == json.loads(OUT.read_bytes()), 'audit drift')
        else:
            with OUT.open('x') as f:
                json.dump(stats, f, indent=1, allow_nan=False)
        print(stats['verified_values'], 'verified')
