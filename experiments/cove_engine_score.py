"""E36. Verify action causality, recover all prefixes, and pair learners and exams."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from experiments import cove_engine as sim, pier_engine_score as old
from experiments.arc_engine_score import interval
from experiments.dune_engine import AT, DATA, digest, require
from experiments.reef_engine_dev import save
from mqr.studies.cove_engine import LIVE, Student, complement, dense

OUT = DATA / 'cove_engine.json'
REPLAY = ('same_reset', 'same_spin')
B = 2500


def draws(order: np.ndarray) -> tuple:
    """Stratified paired draws and a sensitivity analysis without stratification."""
    rng = np.random.default_rng(376001)
    n = len(order)
    users = np.ones((B + 1, n))
    free = np.ones_like(users)
    for s in (1, 2):
        ids = np.flatnonzero(order[:, 0] == s)
        require(len(ids) == n // 2, 'unbalanced order')
        users[1:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1. / len(ids)), B)
    free[1:] = rng.multinomial(n, np.full(n, 1. / n), B)
    boards = np.ones((B + 1, sim.N))
    boards[1:] = rng.multinomial(sim.N, np.full(sim.N, 1. / sim.N), B)
    return users / n, free / n, boards


def spectrum(source: Student, seed: int) -> dict:
    """Check both spectra, including the restricted one that acts after projection."""
    keep = source.branch('keep', seed)
    spin = source.branch('spin', seed)
    z = complement(keep.fixed)
    a, b = dense(keep.compact), dense(spin.compact)
    ra, rb = z.T @ a @ z, z.T @ b @ z
    def gap(p: np.ndarray, q: np.ndarray) -> float:
        return float(np.max(np.abs(np.linalg.eigvalsh(p) - np.linalg.eigvalsh(q))))
    info = dict(full=gap(a, b), restricted=gap(ra, rb),
                relative=float(np.linalg.norm(ra - rb) / np.linalg.norm(ra)))
    require(max(info['full'], info['restricted']) < 1.e-10 and info['relative'] > .1, 'rotation')
    return info


def fit(job: tuple) -> tuple:
    seed, stream = job
    paths, positions = old.views(seed, stream)
    source = Student()
    reviews = []
    for entry in paths['common']:
        answer, _ = old.point(source, entry, True)
        if entry[0] == 6:
            reviews.append(answer)
    require(source.updates == 24 and len(reviews) == 8, 'source budget')
    check = spectrum(source, seed)
    common = source.branch('keep', seed)
    rows = {}
    for arm in (*LIVE, *REPLAY):
        live = arm in LIVE
        model = source.branch(arm.removeprefix('same_'), seed)
        require(np.array_equal(model.w, source.w) and
                np.array_equal(model.fixed, common.fixed) and not model.cards, 'carryover')
        audits = [reviews, [], []]
        answers, steps = [], []
        trajectory = [model.w.copy()]
        recall = [source.w.copy()]
        for entry in paths[arm if live else 'keep']:
            j, _, event, _ = entry
            answer, step = old.point(model, entry, live)
            if j >= 20:
                audits[j - 19].append(answer)
            if event['buy']:
                steps.append(step)
                answers.append(answer)
                trajectory.append(model.w.copy())
                recall.append(model.weights(True))
        require(len(steps) == model.updates == 12 and all(len(a) == 8 for a in audits), 'target budget')
        rows[arm] = dict(w=np.stack(trajectory), old=np.stack(recall), audit=audits,
                         steps=steps, updated=model.updates, answers=answers,
                         fixed=len(model.fixed), drift=model.drift, peak=model.peak, final=model.size(),
                         residual=0., source_size=source.size(), newton=max(model.residuals),
                         backtracks=model.backtracks, iterations=model.iterations,
                         prior=sum(a.nbytes for a in model.compact))
    return rows, positions, check


def prior_boards() -> set:
    ids = old.earlier()
    raw = json.loads(sim.old.OUT.read_text())
    for group in raw['tests'].values():
        for e in group:
            ids.update(old.board_keys(e['history'], (len(e['history']),)))
    for s in raw['streams'].values():
        for branch in s['paths'].values():
            for g in branch:
                ids.update(old.board_keys(g['history'], AT))
    return ids


def ledger(streams: list) -> dict:
    results = {}
    for mode in ('common', *LIVE):
        gs = [g for s in streams for g in s['paths'][mode]]
        events = [e for g in gs for e in g['events']]
        paid = sum(e['buy'] for e in events)
        audit = sum(g['review'] for g in gs) * 8
        require(paid + audit == sum(e['ranks'] is not None for e in events), 'ledger')
        results[mode] = dict(complete=len(gs), black=sum(g['score'] > 0 for g in gs),
                             paid=paid, audit=audit, skipped=len(events) - paid - audit)
    return results


def gates(diff: dict, estimates: dict) -> dict:
    """Primary signs are keep minus comparator. Approximation signs are reversed."""
    controls = ('reset', 'spin')
    direction = all(diff[k]['early'][1] > 0. for k in controls)
    protected = direction and all(diff[k]['worst'][2] < 0. and diff[k]['end'][1] > -.01
                                  and diff[k]['agreement'][1] > -.01 for k in controls)
    compressed = {k: diff[k]['early'][2] < .005 and diff[k]['end'][2] < .005 and
                  diff[k]['worst'][1] > -.005 for k in ('diagonal', 'rank8')}
    return dict(direction=direction, protected=protected, compatible=compressed,
                continued=estimates['keep']['gain'][1] > 0.)


def main() -> None:
    raw = json.loads(sim.OUT.read_text())
    require(raw['inputs'] == sim.manifest() and sim.N == sim.old.N, 'archive mismatch')
    streams = [raw['streams'][str(seed)] for seed in sim.SEEDS]
    orders = np.array([s['order'] for s in streams])
    rows = {a: [] for a in (*LIVE, *REPLAY)}
    live, checks = set(), []
    with ProcessPoolExecutor(max_workers=sim.WORKERS) as pool:
        for entries, boards, check in pool.map(fit, zip(sim.SEEDS, streams, strict=True)):
            for arm in rows:
                rows[arm].append(entries[arm])
            live.update(boards)
            checks.append(check)
    users, loose, cases = draws(orders)
    exam = old.Exam(raw['tests'], cases)
    prior = prior_boards()
    require(len(exam.boards) == 3 * sim.N and not exam.boards & (live | prior), 'reused board')
    code = [Path(__file__), Path(old.__file__)]
    result = dict(raw=digest(sim.OUT), code={p.name: digest(p) for p in code}, seeds=sim.SEEDS,
                  orders=orders.tolist(), seconds=raw['seconds'], replicates=B, spectra=checks,
                  live=len(live), held=len(exam.boards), prior=len(prior),
                  strict=exam.denom[:, 0].tolist(), opposite=int(exam.opp.sum()),
                  agree=int(exam.agree.sum()), games=ledger(streams),
                  estimates={}, details={}, trials={}, difference={})
    for arm, group in rows.items():
        # E35 uses these two tags to include action audit scores only for real trajectories.
        tag = 'main' if arm in LIVE else 'matched'
        values, trials, info = old.metrics(group, orders, exam, tag, users, loose)
        info.pop('residual')
        info.update(effective=sum(step > 0. for r in group for step in r['steps']),
                    backtracked=sum(c > 0 for r in group for c in r['backtracks']),
                    iterations=sum(sum(r['iterations']) for r in group),
                    slowest=max(max(r['iterations']) for r in group),
                    prior=max(r['prior'] for r in group))
        result['details'][arm] = info
        result['estimates'][arm] = {k: interval(v) for k, v in values.items()}
        result['trials'][arm] = trials
        if arm == 'keep':
            first = values
        else:
            result['difference'][arm] = {k: interval(first[k] - v) for k, v in values.items()}
        print(arm, *[interval(values[k]) for k in ('early', 'end', 'worst')], flush=True)
    result['passed'] = gates(result['difference'], result['estimates'])
    save(OUT, result)
    print(result['passed'])


if __name__ == '__main__':
    main()
