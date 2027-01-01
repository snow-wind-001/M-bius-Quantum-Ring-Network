"""E23. Off-trajectory exams. No labels, metrics or exam positions enter an online policy."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from experiments.fjord_engine import (
    FRESH as E22_SEEDS, SEEDS as E21_SEEDS, draw, opening,
)
from experiments.inlet_engine import (
    ARMS, BUDGET, LOCK, LOG, OUT, QUESTIONS, RETENTION, SEEDS, STRATA, TEXT_LOCK, TEXT_SHA,
    checked, classroom, closest, digest, environment, prior, task,
)


def stamp(b) -> str:
    return sha256(bytes(b.move_history)).hexdigest()


def previous_prefixes() -> set:
    prior_ids = set()
    for seed in E21_SEEDS:
        for phase in range(4):
            for j in range(16):
                prior_ids.add(stamp(draw(seed*1000+phase*100+j, phase)[0]))
    for phase in range(4):
        for j in range(48):
            prior_ids.add(stamp(draw(999000+phase*100+j, phase)[0]))
    for seed in E22_SEEDS:
        for phase in range(6):
            for j in range(16):
                prior_ids.add(stamp(opening(seed*1000+phase*100+j, phase)[0]))
    for phase in range(6):
        for j in range(96):
            prior_ids.add(stamp(opening(22900000+phase*100+j, phase)[0]))
    checked(len(prior_ids) == 3328, 'unexpected E21/E22 collisions')
    return prior_ids


def exams(model: tuple, refs: list, used: set) -> tuple:
    x, y = [], []
    for j, ref in enumerate(refs):
        b, pairs, votes, _ = task(233000000+j, 8, model)
        identity = stamp(b)
        checked(identity not in used and ref < 100 and b.is_legal(ref), 'exam collision')
        used.add(identity)
        x.append(votes-.5)
        y.append([closest([ref], p, 0)-.5 for p in pairs])
    x, y = np.asarray(x), np.asarray(y)
    # The two complementary slots are evaluated with identical pairs. If either
    # signal is zero their average hard-decision score is exactly one half.
    gain = (np.sign(x)*y).mean(1)
    xy, xx = (x*y).mean(1), (x*x).mean(1)
    return tuple((gain[idx], xy[idx], xx[idx]) for idx in (slice(QUESTIONS), slice(QUESTIONS, None)))


def exceptions(seq: list) -> np.ndarray:
    """Recover the structural inconsistency from the teacher's initial tree, evaluator only."""
    signs = {('speaker', seq[0].speaker): 0}
    for command in seq[:7]:
        u, v = ('speaker', command.speaker), ('word', command.phrase)
        if u not in signs:
            signs[u] = signs[v] ^ command.orientations[0]
        signs[v] = signs[u] ^ command.orientations[0]
    mask = np.array([signs['speaker', c.speaker] ^ signs['word', c.phrase] ^ c.orientations[0]
                     for c in seq[7:15]], bool)
    checked(mask.sum() == 1, 'wrong number of exceptions')
    return mask


def cohort(log: dict, env: str, name: str) -> dict:
    idx = STRATA.index(env)
    result = []
    for seed in SEEDS:
        seq = environment(seed)
        trials = log['students'][str(seed)]['arms'][env][name]
        person = []
        for phase, row in enumerate(trials):
            p = row['p']
            paid = sum(row['paid'])
            code = 1 - 2*seq[phase].orientations[idx]
            path = code*(2.*np.array(p + [p[-1]]*(BUDGET-paid))-1.)
            stop = abs(path[-1]) >= .96-1.e-14
            person.append(dict(curve=path, final=path[-1], begin=path[0], paid=paid, high=int(stop),
                               bad=int(stop and path[-1]<0), state_step=row['step'], drift=row['drift'],
                               first=row['success'][0], online=np.mean(row['success'])))
        result.append(person)
    return {key:np.array([[r[key] for r in p] for p in result]) for key in result[0][0]}


def draws(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.multinomial(n, np.full(n, 1./n), 5000)/n


def interval(avg: float, values: np.ndarray) -> list:
    return [float(avg), *np.quantile(values, [.025, .975])]


def group(all_rows: dict, mask: np.ndarray, exam: tuple, sw: np.ndarray, bw: np.ndarray) -> dict:
    g, xy, xx = exam
    delta = {}
    n = len(SEEDS)
    size = int(mask[0].sum())
    checked(np.all(mask.sum(1) == size) and size > 0, 'unbalanced assignment')
    ga, gx, gy = bw @ g, bw @ xy, bw @ xx
    for name, raw in all_rows.items():
        v = {k:z[mask].reshape(n, size, *z.shape[2:]) for k, z in raw.items()}
        val = {}
        for k in ('paid', 'bad', 'first', 'online', 'high', 'state_step'):
            a = v[k].mean(1)
            val[k] = (a.mean(), sw @ a)
        for k in ('final', 'begin'):
            a = np.sign(v[k]).mean(1)
            val[k+'_exam'] = (.5+a.mean()*g.mean(), .5+(sw @ a)*ga)
            val[k+'_polarity'] = (.5+.5*a.mean(), .5+.5*(sw @ a))
        m = v['final'].mean(1)
        m2 = (v['final']**2).mean(1)
        val['brier'] = (.25-2.*m.mean()*xy.mean()+m2.mean()*xx.mean(),
                        .25-2.*(sw @ m)*gx+(sw @ m2)*gy)
        delta[name] = val
    out = {}
    for name, vals in delta.items():
        scores = {k:interval(a, b) for k, (a, b) in vals.items()}
        diff = {k:interval(delta['graph'][k][0]-a, delta['graph'][k][1]-b)
                for k, (a, b) in vals.items()}
        trace = all_rows[name]['curve'][mask]
        hit = .5+np.sign(trace)*g.mean() >= .8
        scores['actual_first_hit'] = int(hit.any(1).sum())
        scores['actual_final_hit'] = int(hit[:, -1].sum())
        scores['capped_n80'] = np.where(hit.any(1), hit.argmax(1), BUDGET+1).mean()
        scores['sustained_n80'] = np.where(hit[:, -1], BUDGET+1-np.cumprod(
            hit[:, ::-1], axis=1).sum(1), BUDGET+1).mean()
        scores['polarity_by_purchase'] = (.5+.5*np.sign(trace).mean(0)).tolist()
        scores['actual_exam_by_purchase'] = (.5+g.mean()*np.sign(trace).mean(0)).tolist()
        scores['wrong_confident'] = int(all_rows[name]['bad'][mask].sum())
        scores['paid_total'] = int(all_rows[name]['paid'][mask].sum())
        out[name] = dict(scores=scores, graph_minus=diff)
    return out


def aggregate(rows: dict, test: tuple, review: tuple) -> dict:
    rng = np.random.default_rng(23182)
    sw = draws(rng, len(SEEDS))
    tw, rw = draws(rng, QUESTIONS), draws(rng, RETENTION)
    exceptional = np.stack([exceptions(environment(seed)) for seed in SEEDS])
    ranges = {}
    for key, (start, end) in dict(teach=(0, 7), novel=(7, 15), lexical=(15, 17), revisit=(17, 19),
                                  early_new=(7, 11), late_new=(11, 15), all=(0, 19)).items():
        mask = np.zeros((len(SEEDS), 19), bool)
        mask[:, start:end] = True
        ranges[key] = mask
    rare = np.zeros_like(ranges['novel'])
    rare[:, 7:15] = exceptional
    ranges.update(exception=rare, ordinary=ranges['novel'] & ~rare)
    result = {}
    for env in STRATA:
        arms = {name:cohort(rows, env, name) for name in ARMS[env]}
        summary = {}
        for key, mask in ranges.items():
            if key in ('exception', 'ordinary') and env != 'structured':
                continue
            held = key == 'revisit'
            summary[key] = group(arms, mask, review if held else test, sw, rw if held else tw)
        novel = summary['novel']
        table = novel['table']['graph_minus']
        matched = novel['matched']['graph_minus']
        summary['passed'] = bool(table['paid'][2] < 0. and table['final_exam'][1] >= -.02 and
                                 matched['final_exam'][1] > 0.)
        summary['per_class'] = {
            name:dict(paid=x['paid'].mean(0).tolist(),
                      correctness=x['online'].mean(0).tolist(),
                      polarity=(.5+.5*np.sign(x['final']).mean(0)).tolist(),
                      old_drift=float(x['drift'].max())) for name, x in arms.items()}
        result[env] = summary
    return result


def main() -> None:
    start = perf_counter()
    log = json.loads(LOG.read_text())
    model, h = prior()
    checked(log['plan'] == TEXT_LOCK and log['margins'] == TEXT_SHA and
            log['frozen'] == LOCK and log['proxy'] == h, 'changed exposure')
    used = previous_prefixes()
    for seed in SEEDS:
        row = log['students'][str(seed)]
        replay, paths = classroom(seed, model, None, row['refs'])
        checked(row == replay, 'action, purchase, or posterior mismatch')
        checked(not set(paths) & used and len(set(paths)) == len(paths), 'student collision')
        used.update(paths)
    test, review = exams(model, log['exams'], used)
    result = aggregate(log, test, review)
    live = len(SEEDS)*19*BUDGET
    totals = dict(old_coordinates=1024, new_live=live, held=QUESTIONS, revisit=RETENTION,
                  total_calls=live+QUESTIONS+RETENTION,
                  unique_with_prior=len(used), terminal_short_games=live*sum(map(len, ARMS.values())))
    record = dict(plan=TEXT_LOCK, frozen=LOCK, teachers=digest(LOG), ledger=totals,
                  fixed_direction_exam=.5+test[0].mean(), fixed_direction_return=.5+review[0].mean(),
                  seconds=perf_counter()-start, **result)
    OUT.write_text(json.dumps(record, allow_nan=False, separators=(',', ':'))+'\n')
    for name in STRATA:
        print(name, result[name]['passed'])
        for arm, v in result[name]['novel'].items():
            print(arm, [round(x, 5) for x in v['scores']['final_exam']],
                  round(v['scores']['paid'][0], 3), v['scores']['wrong_confident'],
                  [round(x, 5) for x in v['graph_minus']['final_exam']])


if __name__ == '__main__':
    main()
