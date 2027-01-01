"""E31. Replay all paid post-move cards before testing on untouched paired boards."""
from __future__ import annotations

import json

import numpy as np

from experiments import arc_engine as sim
from experiments.dune_engine import AT, DATA, TEXT, TEXTFILE, digest, require
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import L, R, Ranker, features, rank_receipt
from mqr.studies.tidal_engine import Delay, GoBoard, public

OUT = DATA/'arc_engine.json'
ARMS = ('main', 'fresh', 'cold', 'source', 'shape', 'free', 'mute', 'one')
REPS = 5000


def observe(history: list, menu: list) -> tuple:
    """Only pre-move board history and menu are public inputs."""
    board, delay = GoBoard(10), Delay(8)
    for p in history:
        board.play(p)
        delay.push(p)
    x, legal, _ = public(board, delay, menu[:2])
    require(legal[menu].all() and len(set(menu)) == 16, 'menu')
    require(delay.rows == [p + 1 for p in history[-8:][::-1]], 'ring')
    return x[menu], tuple(board.board)


def replay(arm: str, observed: dict) -> dict:
    """A separate source copy can serve recall in the two restart arms."""
    trace = observed['main']
    if arm == 'fresh':
        trace = trace[:48] + observed['fresh'] + trace[96:]
    student = Ranker()
    w_source, w_other = [student.w.copy()], []
    picks, steps, buys, updates = [], [], [], []
    separate = arm in ('cold', 'fresh')
    for j, (event, x) in enumerate(trace):
        if j == 48:
            prev_peak = student.peak
            if separate:
                student = Ranker()
            student.switch(protect=arm != 'free')
            w_other.append(student.w.copy())
        x = features(x, mute=arm == 'mute')
        pick, score = student.propose(x, event['choices'])
        if separate and j >= 96:
            z = (x[1]-x[0]) @ w_source[-1]
            pick = int(z > 0. or (z == 0. and event['choices'][1] < event['choices'][0]))
        buy = j < 96 and arm != 'shape' and (arm != 'source' or j < 48)
        require(not buy or event['buy'], 'unpaid feedback')
        p, q = event['p'][:2]
        answer = int(q > p) - int(q < p)
        picks.append(answer * (2*pick-1))
        prev = student.updates
        step = 0.
        if buy:
            receipt = answer if arm == 'one' else rank_receipt(event['p'])
            step = student.learn(x, receipt)
        if arm == 'main' or (arm == 'fresh' and j < 96):
            require((pick, score, buy, step) ==
                    (event['pick'], event['score'], event['buy'], event['step']), 'live replay')
        if j < 96:
            steps.append(step)
            buys.append(int(buy))
            updates.append(student.updates-prev)
            (w_source if j < 48 else w_other).append(student.w.copy())
    backup = student.w.nbytes if separate else 0
    return dict(a=np.array(w_source), b=np.array(w_other), picks=np.array(picks),
                steps=np.array(steps), buys=np.array(buys), updates=np.array(updates),
                anchors=len(student.targets), drift=student.drift,
                peak=max(prev_peak, student.peak + backup), final=student.size()+backup)


class Exam:
    """Every item is scored on all 120 pairs. Each board remains one sampling unit."""

    def __init__(self, cases: list):
        profiles, boards = zip(*(observe(r['history'], r['choices']) for r in cases))
        self.boards = set(boards)
        self.x = np.stack(profiles).astype(float)
        self.muted = np.stack([features(x, True) for x in self.x])
        p = np.array([r['p'] for r in cases])
        self.y = np.sign(p[:, R]-p[:, L]).astype(np.int8)
        self.strict = self.y != 0
        self.positive = self.strict & (p[:, R] > 0) & (p[:, L] > 0)
        ids = np.array([r['choices'] for r in cases])
        self.tie = ids[:, R] < ids[:, L]

    def correct(self, w: np.ndarray, muted: bool) -> tuple:
        """Return correct strict counts per checkpoint and board, plus final hard counts."""
        x = self.muted if muted else self.x
        field = (w @ x.reshape(-1, x.shape[-1]).T).reshape(len(w), len(x), -1)
        margin = field[:, :, R] - field[:, :, L]
        correct = ((margin > 0) | ((margin == 0) & self.tie)) == (self.y > 0)
        return ((correct & self.strict).sum(2), (correct[-1] & self.positive).sum(1))


def times(curve: np.ndarray) -> tuple:
    """First and persistent N80. A 49th index denotes failure given 48 purchases."""
    good = curve >= .8
    first = np.where(good.any(-1), good.argmax(-1), good.shape[-1])
    stable = np.where(good.all(-1), 0, good.shape[-1]-(~good[..., ::-1]).argmax(-1))
    return first, stable


def event_summary(rows: list) -> dict:
    report = {}
    for label, group in [('source', slice(0, 48)), ('target', slice(48, 96)),
                         ('review', slice(96, 104))]:
        picks = np.stack([r['picks'][group] for r in rows])
        strict = (picks != 0).sum(1)
        score = (picks == 1).sum(1)
        costs = sum(r['buys'][group].sum() for r in rows)
        report[label] = dict(correct=int(score.sum()), strict=int(strict.sum()), total=picks.size,
                             paid=int(costs), updated=int(sum(r['updates'][group].sum() for r in rows)),
                             step=float(sum(r['steps'][group].sum() for r in rows)/max(costs, 1)),
                             half=float((1.+picks.mean())/2))
    return dict(episodes=report, anchors=sum(r['anchors'] for r in rows),
                max_drift=max(r['drift'] for r in rows), peak=max(r['peak'] for r in rows),
                final=max(r['final'] for r in rows))


def summaries(curve: np.ndarray) -> dict:
    first, stable = times(curve)
    return dict(start=float(curve[:, 0].mean()), final=float(curve[:, -1].mean()),
                first=first.tolist(), stable=stable.tolist(), censored=int((first == 49).sum()),
                no_loss_failed=int((stable == 49).sum()), free=int((first == 0).sum()),
                mean_capped=float(first.mean()), mean_stable_capped=float(stable.mean()),
                reached_by=[int((first <= n).sum()) for n in (0, 1, 8, 16, 24, 32, 48)],
                stable_by=[int((stable <= n).sum()) for n in (0, 1, 8, 16, 24, 32, 48)])


def measured(source: np.ndarray, rows: list, exams: list, arm: str) -> tuple:
    """Counts [student,checkpoint,board]. No test signal ever reaches replay()."""
    a, b, keep, positive = [], [], [], []
    separate = arm in ('cold', 'fresh')
    for row, d in zip(rows, source, strict=True):
        w = np.concatenate((row['a'], row['b'])) if not separate else row['a']
        old, _ = exams[d].correct(w, arm == 'mute')
        a.append(old[:49])
        keep.append(np.broadcast_to(old[48], (49, sim.N)) if separate else old[49:])
        new, pos = exams[1-d].correct(row['b'], arm == 'mute')
        b.append(new)
        positive.append(pos)
    return np.array(a), np.array(b), np.array(keep), np.array(positive)


def estimates(source: np.ndarray, arrays: tuple, exams: list, users: np.ndarray,
              boards: np.ndarray) -> tuple:
    """Crossed bootstrap by student and matched board pair. Row zero is the sample."""
    a, b, keep, pos = arrays
    stats, individual = {}, {}
    for key in ('a', 'b', 'keep'):
        individual[key] = np.empty((len(source), 49))
    for d in (0, 1):
        ix = np.flatnonzero(source == d)
        strict = [ex.strict.sum(1) for ex in exams]
        old_n = boards @ strict[d]
        new_n = boards @ strict[1-d]
        positive_n = boards @ exams[1-d].positive.sum(1)
        total = boards.sum(1) * len(L)
        require(min(old_n.min(), new_n.min(), positive_n.min()) > 0, 'empty stratum')

        def average(name: str, mat: np.ndarray) -> None:
            vals = (users[:, ix] * mat).sum(1)
            stats[name] = stats.get(name, 0.) + vals

        for key, hits, denom in [('a', a, old_n), ('b', b, new_n), ('keep', keep, old_n)]:
            curves = np.einsum('rt,sjt->rsj', boards, hits[ix], optimize=True)/denom[:, None, None]
            individual[key][ix] = curves[0]
            if key == 'keep':
                average('forget', curves[:, :, 0] - curves.min(2))
                average('old_end', curves[:, :, -1])
                continue
            first, stable = times(curves)
            average(key+'_n80', first)
            average(key+'_stable_n80', stable)
            average(key+'_reached', first < 49)
            average(key+'_paid_reached', (first > 0) & (first < 49))
            average(key+'_start', curves[:, :, 0])
            average(key+'_end', curves[:, :, -1])
            average(key+'_gain', curves[:, :, -1]-curves[:, :, 0])
            average(key+'_one', curves[:, :, 1])
            average(key+'_32', curves[:, :, 32])
            if key == 'b':
                average('b_half', .5+(curves[:, :, -1]-.5)*(new_n/total)[:, None])
                average('b_positive', (boards @ pos[ix].T)/positive_n[:, None])
    return stats, individual


def interval(draws: np.ndarray) -> list:
    return [float(draws[0]), *np.quantile(draws[1:], [.025,.975]).tolist()]


def transfer(incumbent: list, baseline: list) -> dict:
    """Ratios are defined only for two successes and a positive cold cost."""
    a, b = np.array(incumbent), np.array(baseline)
    valid = (a < 49) & (b < 49) & (b > 0)
    return dict(pairs=int(valid.sum()), ratio=float((1-a[valid]/b[valid]).mean())
                if valid.any() else None,
                faster=int((a < b).sum()), slower=int((a > b).sum()),
                equal=int((a == b).sum()), both_censored=int(((a == 49) & (b == 49)).sum()))


def draw(source: np.ndarray) -> tuple:
    rng = np.random.default_rng(317500)
    users = np.ones((REPS+1, len(source)))
    for d in (0, 1):
        ix = np.flatnonzero(source == d)
        users[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1./len(ix)), REPS)
    boards = np.ones((REPS+1, sim.N))
    boards[1:] = rng.multinomial(sim.N, np.full(sim.N, 1./sim.N), REPS)
    return users/len(source), boards


def main() -> None:
    raw = json.loads(sim.OUT.read_text())
    require(raw['inputs'] == sim.inputs(), 'manifest')
    keys = json.loads(TEXTFILE.read_text())['keys']
    require(all(keys[v]['code'] == 0 for v in TEXT[0]), 'request')
    streams = [raw['streams'][str(seed)] for seed in sim.SEEDS]
    source = np.array([s['source'] for s in streams])
    rows = {k:[] for k in ARMS}
    live, previous = set(), set()
    for s in streams:
        observed = {'main': [], 'fresh': []}
        for kind, games in s['games'].items():
            for g in games:
                require(g['history'][-2:] == [100, 100], 'not finished')
                for t, event in zip(AT, g['events'], strict=True):
                    x, board = observe(g['history'][:t], event['choices'])
                    require(g['history'][t] == event['choices'][event['pick']], 'move')
                    live.add(board)
                    observed[kind].append((event, x))
        for arm in ARMS:
            rows[arm].append(replay(arm, observed))
    print('all training moves checked', flush=True)
    tests = [raw['tests'][str(j)] for j in range(sim.N)]
    for a, b in tests:
        require(a['history'][:8] == b['history'][:8] and
                len(a['history']) == len(b['history']), 'unpaired')
    exams = [Exam([row[d] for row in tests]) for d in (0, 1)]
    for case in json.loads((DATA/'tidal_engine_games.json').read_text())['panels'].values():
        b = GoBoard(10)
        for p in case['history']:
            b.play(p)
        previous.add(tuple(b.board))
    held = exams[0].boards | exams[1].boards
    require(len(held) == 2*sim.N and not held & (live | previous), 'reused board')
    users, boards = draw(source)
    result = dict(raw=digest(sim.OUT), code=digest(sim.ROOT/'experiments/arc_engine_score.py'),
                  n_draws=REPS, seeds=sim.SEEDS, source=source.tolist(), seconds=raw['seconds'],
                  live_boards=len(live), held=len(held), previous=len(previous),
                  strict=[int(ex.strict.sum()) for ex in exams],
                  positive=[int(ex.positive.sum()) for ex in exams], arms={}, contrast={})
    games = {}
    for group, start, stop, kind in [('source', 0, 6, 'main'), ('target', 6, 12, 'main'),
                                     ('review', 12, 13, 'main'), ('fresh', 0, 6, 'fresh')]:
        gs = [g for s in streams for g in s['games'][kind][start:stop]]
        games[group] = dict(count=len(gs), black=sum(g['score'] > 0 for g in gs),
                            mean_length=float(np.mean([len(g['history']) for g in gs])))
    result['games'] = games
    allstats = {}
    for arm in ARMS:
        arrays = measured(source, rows[arm], exams, arm)
        stats, individual = estimates(source, arrays, exams, users, boards)
        allstats[arm] = stats
        entry = event_summary(rows[arm])
        entry.update(intervals={k:interval(v) for k,v in stats.items()},
                     curves={k:v.tolist() for k,v in individual.items()})
        for key in ('a', 'b'):
            curve = individual[key]
            entry[key] = summaries(curve)
            entry[key]['by_domain'] = {sim.DOMAINS[d]:summaries(curve[source == (d if key == 'a' else 1-d)])
                                       for d in (0,1)}
        result['arms'][arm] = entry
        if arm != 'main':
            result['contrast'][arm] = {k:interval(allstats['main'][k]-v) for k,v in stats.items()}
        print(arm, entry['intervals']['b_end'], entry['b']['first'], flush=True)
    result['primary_pass'] = all(result['contrast'][arm]['b_end'][1] > 0 for arm in ('source','cold'))
    result['cost64'] = interval(allstats['main']['a_one']-allstats['one']['a_32'])
    result['cost96'] = interval(allstats['main']['a_one']-allstats['one']['a_end'])
    result['transfer'] = {
        arm:{key:transfer(result['arms']['main']['b'][key], result['arms'][arm]['b'][key])
             for key in ('first','stable')}
        for arm in ('fresh','cold')}
    result['calls'] = dict(teaching=12*18*8, review=12*8, exam=2*sim.N, development=84)
    save(OUT, result)


if __name__ == '__main__':
    main()
