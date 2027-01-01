"""Replay cohort two, including an equal-payment comparison with cohort one's rule."""
from __future__ import annotations

import json

import numpy as np

from experiments import arc_engine as base
from experiments import arc_engine_log as live
from experiments import arc_engine_score as score
from experiments.dune_engine import AT, DATA, ROOT, TEXT, TEXTFILE, digest, require
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import features, rank_receipt
from mqr.studies.arc_engine_log import LogRanker
from mqr.studies.tidal_engine import GoBoard

OUT = DATA/'arc_engine_log.json'


def replay(arm: str, observed: dict) -> dict:
    """Strictly replay GTP-facing decisions. Other learners see the same paid cards."""
    if arm == 'ridge':
        return score.replay('ridge', observed)
    sequence = observed['main']
    restart = arm in ('fresh', 'cold')
    if arm == 'fresh':
        sequence = sequence[:48]+observed['fresh']+sequence[96:]
    model = LogRanker()
    a = [model.w.copy()]
    b = []
    picks, steps, buys, updates = [], [], [], []
    for j, (event, rows) in enumerate(sequence):
        if j == 48:
            peak = model.peak
            if restart:
                model = LogRanker()
            model.switch(arm != 'free')
            b.append(model.w.copy())
        x = features(rows, arm == 'mute')
        if restart and j >= 96:
            gap = (x[1]-x[0]) @ a[-1]
            pick = int(gap > 0 or (gap == 0 and event['choices'][1] < event['choices'][0]))
        else:
            pick, gap = model.propose(x, event['choices'])
        pay = j < 96 and arm != 'shape' and (arm != 'source' or j < 48)
        require(not pay or event['buy'], 'unpaid')
        p, q = event['p'][:2]
        y = int(q > p) - int(q < p)
        picks.append(y*(2*pick-1))
        previous = model.updates
        delta = model.learn(x, y if arm == 'one' else rank_receipt(event['p'])) if pay else 0.
        if arm == 'main' or (arm == 'fresh' and j < 96):
            require((pick, gap, pay, delta) ==
                    (event['pick'], event['score'], event['buy'], event['step']), 'replay')
        if j < 96:
            steps.append(delta)
            buys.append(int(pay))
            updates.append(model.updates-previous)
            (a if j < 48 else b).append(model.w.copy())
    backup = model.w.nbytes if restart else 0
    return dict(a=np.array(a), b=np.array(b), picks=np.array(picks), steps=np.array(steps),
                buys=np.array(buys), updates=np.array(updates), anchors=len(model.targets),
                drift=model.drift, peak=max(peak, model.peak+backup), final=model.size()+backup)


def boards(history: list, turns: tuple) -> set:
    board = GoBoard(10)
    observed = set()
    for t, p in enumerate(history, 1):
        board.play(p)
        if t in turns:
            observed.add(tuple(board.board))
        if t == max(turns):
            break
    return observed


def prior_boards() -> set:
    previous = set()
    for r in json.loads((DATA/'tidal_engine_games.json').read_text())['panels'].values():
        previous.update(boards(r['history'], (len(r['history']),)))
    cohort = json.loads(base.OUT.read_text())
    for pair in cohort['tests'].values():
        for row in pair:
            previous.update(boards(row['history'], (len(row['history']),)))
    for student in cohort['streams'].values():
        for path in student['games'].values():
            for g in path:
                previous.update(boards(g['history'], AT))
    return previous


def actions(rows: list, users: np.ndarray) -> dict:
    """Point and student-level uncertainty in pooled strict action rates."""
    hits = np.stack([r['picks'][48:96] for r in rows])
    count = users @ (hits != 0).sum(1)
    require(count.min() > 0, 'action denominator')
    return {'strict':(users @ (hits == 1).sum(1))/count, 'half':(1.+users @ hits.mean(1))/2.}


def main() -> None:
    raw = json.loads(live.OUT.read_text())
    require(raw['inputs'] == live.inputs(), 'manifest')
    keys = json.loads(TEXTFILE.read_text())['keys']
    require(all(keys[v]['code'] == 0 for v in TEXT[0]), 'instruction')
    students = [raw['streams'][str(seed)] for seed in live.SEEDS]
    source = np.array([r['source'] for r in students])
    rows = {k:[] for k in (*score.ARMS, 'ridge')}
    positions = set()
    for student in students:
        observed = {'main':[], 'fresh':[]}
        for path, games in student['games'].items():
            for g in games:
                require(g['history'][-2:] == [100,100], 'unfinished')
                for t, event in zip(AT,g['events'],strict=True):
                    x, board = score.observe(g['history'][:t], event['choices'])
                    require(g['history'][t] == event['choices'][event['pick']], 'action')
                    positions.add(board)
                    observed[path].append((event, x))
        for arm in rows:
            rows[arm].append(replay(arm, observed))
    tests = [raw['tests'][str(j)] for j in range(base.N)]
    for a, b in tests:
        require(a['history'][:8] == b['history'][:8] and
                len(a['history']) == len(b['history']), 'prefix')
    exams = [score.Exam([pair[d] for pair in tests]) for d in (0,1)]
    held = exams[0].boards | exams[1].boards
    previous = prior_boards()
    require(len(held) == 2*base.N and not held & (positions | previous), 'exam overlap')
    users, samples = score.draw(source)
    result = dict(raw=digest(live.OUT), code=digest(ROOT/'experiments/arc_engine_log_score.py'),
                  metric=digest(ROOT/'experiments/arc_engine_score.py'),
                  n_draws=score.REPS, seeds=live.SEEDS, source=source.tolist(), seconds=raw['seconds'],
                  live_boards=len(positions), held=len(held), previous=len(previous),
                  strict=[int(e.strict.sum()) for e in exams],
                  positive=[int(e.positive.sum()) for e in exams], arms={}, contrast={})
    games = {}
    for group, start, stop, kind in [('source', 0, 6, 'main'), ('target', 6, 12, 'main'),
                                     ('review', 12, 13, 'main'), ('fresh', 0, 6, 'fresh')]:
        gs = [g for s in students for g in s['games'][kind][start:stop]]
        games[group] = dict(count=len(gs), black=sum(g['score'] > 0 for g in gs),
                            mean_length=float(np.mean([len(g['history']) for g in gs])))
    result['games'] = games
    allstats = {}
    for arm, group in rows.items():
        arrays = score.measured(source, group, exams, arm)
        stats, individual = score.estimates(source, arrays, exams, users, samples)
        stats.update({'action_'+k:v for k,v in actions(group,users).items()})
        allstats[arm] = stats
        entry = score.event_summary(group)
        entry.update(intervals={k:score.interval(v) for k,v in stats.items()},
                     curves={k:v.tolist() for k,v in individual.items()})
        for key in ('a', 'b'):
            curve = individual[key]
            entry[key] = score.summaries(curve)
            entry[key]['by_domain'] = {
                base.DOMAINS[d]:score.summaries(curve[source == (d if key == 'a' else 1-d)])
                for d in (0,1)}
        result['arms'][arm] = entry
        if arm != 'main':
            result['contrast'][arm] = {k:score.interval(allstats['main'][k]-v) for k,v in stats.items()}
        print(arm, entry['intervals']['b_end'], entry['b']['first'], flush=True)
    result['primary_pass'] = all(result['contrast'][a]['b_end'][1] > 0 for a in ('source','cold'))
    result['changed_rule_pass'] = result['contrast']['ridge']['b_end'][1] > 0
    result['cost64'] = score.interval(allstats['main']['a_one']-allstats['one']['a_32'])
    result['cost96'] = score.interval(allstats['main']['a_one']-allstats['one']['a_end'])
    result['transfer'] = {
        arm:{key:score.transfer(result['arms']['main']['b'][key], result['arms'][arm]['b'][key])
             for key in ('first','stable')}
        for arm in ('fresh','cold')}
    result['calls'] = dict(teaching=12*18*8, review=12*8, exam=2*base.N)
    save(OUT, result)


if __name__ == '__main__':
    main()
