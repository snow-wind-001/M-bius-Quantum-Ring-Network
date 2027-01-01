"""Replay locked E22 interaction logs. All reference access stays in this evaluator."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from experiments.fjord_engine import (
    ARMS, FRESH, KINDS, LOCK, LOG, N_EXAM, OLD_SHA, OUT, PLAN_SHA, SEEDS, TEXT, TRAINING,
    audit, bisectors, closest, digest, draw, features, menu, opening, package, play,
    predict, spatial,
)
from mqr.studies.estuary_engine import STATES, sigmoid


def panel(models: dict, phase: int, refs: list, seen: set) -> dict:
    """One exam board contributes eight pairs and both polarities to all conditions."""
    tables = {name: [] for name in (*KINDS, 'uniform', 'legacy', 'truth', 'id', 'ref', 'top')}
    for j, ref in enumerate(refs):
        b, d, r = opening(22900000 + phase*100 + j, phase)
        stamp = sha256(bytes(b.move_history)).hexdigest()
        if stamp in seen:
            raise ValueError('Exam prefix reused')
        seen.add(stamp)
        pairs = [menu(b, r, 2) for _ in range(8)]
        legacy = np.stack([features(b.board, d, pair) for pair in pairs])
        x, valid = spatial(b, d)
        if not valid[ref]:
            raise ValueError('Invalid exam label')
        mask = bisectors(np.array(pairs))
        near = np.array([closest([ref], pair, 0) for pair in pairs])
        if not np.array_equal(mask[:, ref], near):
            raise ValueError('Incorrect distances')
        tables['legacy'].append(legacy)
        tables['truth'].append(np.stack((near, 1-near), 1))
        tables['id'].append(stamp)
        tables['ref'].append(ref)
        tables['uniform'].append((mask @ valid.astype(float))/valid.sum())
        top = []
        for name, (net, temp) in models.items():
            q = predict(net, x, valid, temp)
            tables[name].append(np.clip(mask @ q.T, 0., 1.))
            top.append(int(q[2].argmax() == ref))
        tables['top'].append(top)
    return {k: np.stack(v) for k, v in tables.items()}


def probabilities(name: str, state: np.ndarray, data: dict, order: list) -> np.ndarray:
    if name == 'legacy':
        z = sigmoid(data['legacy'] @ state[:, 1:].T)
        raw = .5 + ((z - .5)*state[:, 0]) @ STATES
    else:
        k = 'bit' if name == 'bit' else 'rich'
        raw = .5 + (data[k] - .5) @ state
    return np.clip(raw[:, :, np.argsort(order)], 0., 1.)


def evaluate(name: str, states: list, row: dict, data: dict, order: list) -> dict:
    target = data['truth']
    all_scores = []
    for state in states:
        pred = probabilities(name, state, data, order)
        all_scores.append(float(((pred > .5) == target).mean()))
    paid = sum(row['paid'])
    if len(all_scores) != paid+1:
        raise ValueError('Missing checkpoints')
    correct = ((pred > .5) == target).mean(2)
    conf = abs(data['rich'][:, :, 2] - .5)
    index = np.arange(len(conf))
    # Teacher polarity is only made available offline to evaluate the geometry.
    if name != 'legacy':
        k = 'bit' if name == 'bit' else 'rich'
        known = ((data[k][:, :, 2] > .5) == target[:, :, 0])
        disagreement = ((pred[:, :, 0] > .5) != (data[k][:, :, 2] > .5)).mean()
    else:
        known = np.full_like(correct, .5)
        disagreement = 0.
    return dict(scores=all_scores, boards=correct.mean(1), end=all_scores[-1],
                high=correct[index, conf.argmax(1)].mean(),
                low=correct[index, conf.argmin(1)].mean(),
                brier=((pred-target)**2).mean((1, 2)),
                prior_direction=known.mean(), disagreement=disagreement,
                n80=next((i for i, val in enumerate(all_scores) if val >= .8), 17),
                sustained=next((i for i in range(len(all_scores)) if min(all_scores[i:]) >= .8), 17),
                paid=paid, stopped=int(row['stop'] is not None), step=row['step'],
                online=np.mean(row['success']))


def bootstrap(x: np.ndarray, learner: np.ndarray, question: list) -> list:
    """Paired crossed student × exam-board resampling. Shape [student,phase,board]."""
    draws = np.zeros(len(learner))
    for i, qw in enumerate(question):
        draws += ((learner @ x[:, i]) * qw).sum(1)
    draws /= len(question)
    return [float(x.mean()), *np.quantile(draws, [.025, .975])]


def summarize(results: dict) -> dict:
    values = {}
    for name, rows in results.items():
        values[name] = {key: np.array([[v[key] for v in user] for user in rows])
                        for key in rows[0][0] if key != 'scores'}
    averages = {}
    for name, vals in values.items():
        out = {k: v.mean(0).tolist() for k, v in vals.items() if k not in ('boards', 'brier')}
        out['brier'] = vals['brier'].mean((0, 2)).tolist()
        out['total_paid'] = int(vals['paid'].sum())
        out['first_hit'] = (vals['n80'] <= 16).sum(0).tolist()
        out['final_hit'] = (vals['end'] >= .8).sum(0).tolist()
        out['sustained_hit'] = (vals['sustained'] <= 16).sum(0).tolist()
        out['revisited_max_drift'] = 0.  # play() checks exact equality after each subsequent phase.
        averages[name] = out
    rng = np.random.default_rng(220221)
    draws = 5000
    ns = len(FRESH)
    sw = rng.multinomial(ns, np.full(ns, 1./ns), draws)/ns
    bw = [rng.multinomial(N_EXAM, np.full(N_EXAM, 1./N_EXAM), draws)/N_EXAM for _ in range(6)]
    pooled = {}
    for label, subset in [('later', slice(1, 6)), ('original', slice(4)),
                          ('negative', slice(4, 6)), ('all', slice(6))]:
        other = {}
        for name, v in values.items():
            one = dict(accuracy=bootstrap(v['boards'][:, subset], sw, bw[subset]),
                       brier=bootstrap(v['brier'][:, subset], sw, bw[subset]),
                       high_confidence=v['high'][:, subset].mean(),
                       low_confidence=v['low'][:, subset].mean(),
                       online=v['online'][:, subset].mean(),
                       paid=v['paid'][:, subset].mean())
            for key in ('boards', 'brier'):
                delta = values['auto'][key][:, subset]-v[key][:, subset]
                one[key+'_difference'] = bootstrap(delta, sw, bw[subset])
            cost = (values['auto']['paid'][:, subset]-v['paid'][:, subset]).mean(1)
            one['cost_difference'] = [cost.mean(), *np.quantile(sw @ cost, [.025, .975])]
            other[name] = one
        pooled[label] = other
    later = pooled['later']
    passed = (later['reset']['boards_difference'][1] >= -.02 and
              later['same']['boards_difference'][1] > 0. and
              later['reset']['cost_difference'][2] < 0.)
    return dict(mean=averages, pooled=pooled, joint_test=bool(passed))


def geometry(panels: list) -> dict:
    """Diagnostic reference integration with the *correct* direction fixed by evaluator."""
    rng = np.random.default_rng(22804)
    bw = [rng.multinomial(N_EXAM, np.full(N_EXAM, 1./N_EXAM), 5000)/N_EXAM for _ in range(6)]
    sw = np.ones((5000, 1))
    truth = np.stack([v['truth'][:, :, 0] for v in panels])
    prob = {name: np.stack([d[name][:, :, 2] for d in panels]) for name in KINDS}
    prob['uniform'] = np.stack([v['uniform'] for v in panels])
    score = {k: (v > .5) == truth for k, v in prob.items()}
    report = {}
    top = np.stack([d['top'] for d in panels])
    for name, x in score.items():
        category = dict(phases=x.mean((1, 2)).tolist(), brier=float(((prob[name]-truth)**2).mean()),
                        overall=bootstrap(x.mean(2)[None], sw, bw),
                        gap=bootstrap((score['rich'].astype(float)-x).mean(2)[None], sw, bw))
        if name in KINDS:
            category['exact'] = float(top[:, :, KINDS.index(name)].mean())
        report[name] = category
    conf = .5+abs(prob['rich']-.5)
    one = score['rich']
    def selected(index: np.ndarray) -> list:
        outcome = np.take_along_axis(one, index[:, :, None], axis=2)
        return bootstrap(outcome.mean(2)[None], sw, bw)
    report['top_pair'] = selected(conf.argmax(2))
    report['bottom_pair'] = selected(conf.argmin(2))
    report['bins'] = []
    for j in range(5):
        mask = ((conf >= .5+j*.1) & (conf < .6+j*.1 if j < 4 else conf <= 1.))
        if mask.any():
            report['bins'].append(dict(lower=.5+j*.1, n=int(mask.sum()),
                                       expected=conf[mask].mean(), actual=one[mask].mean()))
    return report


def main() -> None:
    t = perf_counter()
    e = json.loads(LOG.read_text())
    models, hashes = package()
    if (e['model'] != hashes or e['frozen'] != LOCK or e['plan'] != PLAN_SHA or
            e['prior'] != OLD_SHA or e['text'] != digest(TEXT)):
        raise ValueError('Protocol changed')
    seen = set()
    for seed in SEEDS:
        for phase in range(4):
            for j in range(16):
                b, _, _ = draw(seed*1000 + phase*100 + j, phase)
                seen.add(sha256(bytes(b.move_history)).hexdigest())
    for phase in range(4):
        for j in range(48):
            b, _, _ = draw(999000+phase*100+j, phase)
            seen.add(sha256(bytes(b.move_history)).hexdigest())
    if len(seen) != 1216:
        raise ValueError('Prior overlap')
    paths = []
    for seed in FRESH:
        row = e['activities'][str(seed)]
        replay, traces, used = play(seed, models, None, row['labels'])
        if replay != row or set(used) & seen or len(set(used)) != 96:
            raise ValueError('Trace or uniqueness failure')
        seen.update(used)
        paths.append(traces)
    # No scoring until all materialized requests and transitions have been replayed.
    panels = [panel(models, k, refs, seen) for k, refs in enumerate(e['exams'])]
    results = {name: [] for name in ARMS}
    raw = json.loads(TEXT.read_text())['margins']
    for seed, traces in zip(FRESH, paths):
        for name in ARMS:
            summary = []
            for phase in range(6):
                order, _ = audit(seed, phase, raw)
                row = e['activities'][str(seed)]['students'][name][phase]
                summary.append(evaluate(name, traces[name][phase], row, panels[phase], order))
            results[name].append(summary)
    summary = summarize(results)
    diagnostics = geometry(panels)
    trajectories = {name: [[row['scores'] for row in rows] for rows in users]
                    for name, users in results.items()}
    report = dict(plan=PLAN_SHA, frozen=LOCK, prior=OLD_SHA, log=digest(LOG),
                  trained=digest(TRAINING), student_count=len(FRESH), engine_version=e['version'],
                  distinct_prefixes=len(seen), offline_supervision=1024,
                  new_engine_queries=len(FRESH)*96+6*N_EXAM, exam_positions=6*N_EXAM,
                  terminal_games=len(FRESH)*96*len(ARMS), trajectories=trajectories,
                  geometry=diagnostics, summary=summary, scoring_seconds=perf_counter()-t)
    OUT.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print('geometry', diagnostics, flush=True)
    print('joint', summary['joint_test'])
    for k, v in summary['pooled']['later'].items():
        print(k, v['accuracy'], v['boards_difference'], v['paid'], flush=True)


if __name__ == '__main__':
    main()
