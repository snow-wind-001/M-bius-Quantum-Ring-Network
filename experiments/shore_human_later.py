"""E19 out-of-fold pricing on early users, then a later, unused rating window."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from experiments.harbor_natural import embedding
from experiments.keel_ratings import OUT as TITLES
from experiments.shore_human import (
    CACHE, FIT, Group, KINDS, ROOT, Ridge, after_first, blocks, checked, columns, interval,
    organize, parts, partitions, source,
)
from mqr.studies.shore_human import Trials, directions

PLAN = ROOT/'analysis/shore_human_later_plan.md'
LOCK = '6713199d5c0c8cac110c53105f2b6ac8e3a6c532cd6dcff0852cdf627d78889b'
OUT = ROOT/'analysis/results/shore_human_later.json'


def static_features(early: np.ndarray, genres: np.ndarray) -> tuple:
    """No E13 development-chosen smoothing or temporal parameters."""
    digest = sha256(CACHE.read_bytes()).hexdigest()
    checked(json.loads(TITLES.read_text())['sha256'] == digest, 'title cache')
    with np.load(CACHE, allow_pickle=False) as z:
        title = z['title']
    table = np.ones((len(genres), 5))
    np.add.at(table, (early[:, 1], early[:, 2]-1), 1.)
    votes = table/table.sum(1, keepdims=True)
    shared = embedding(early, genres, votes[:, 3:].sum(1), table.sum(1)-5)
    return np.column_stack((shared[:, :-8], title, shared[:, -8:])), votes


def posterior(items: Trials) -> np.ndarray:
    """Store post-update states for evaluation only. Each step reads just its own bit."""
    n, t, d = items.x.shape
    states = np.zeros((n, t+1, d))
    cov = np.tile(.25*np.eye(d), (n, 1, 1))
    for k in range(t):
        x = items.x[:, k]
        v = np.einsum('nij,nj->ni', cov, x)
        gain = v/(1+(v*x).sum(1, keepdims=True))
        error = items.bit[:, k]-items.base[:, k]-(states[:, k]*x).sum(1)
        states[:, k+1] = states[:, k]+gain*error[:, None]
        cov -= gain[:, :, None]*v[:, None, :]
    return states


def prepared(group: Group, x: np.ndarray, votes: np.ndarray, kind: str) -> tuple:
    a, revisit, b, exam = group.lessons(x, votes, kind)
    old = posterior(a)[:, -1].copy()
    old.flags.writeable = False
    scores = parts(exam.x, old)
    protected = (revisit.base+parts(revisit.x, old).sum(2)).clip(0., 1.)
    path = posterior(b)
    projected = []
    for j in range(path.shape[1]):
        features = parts(exam.x, path[:, j])
        projected.append(np.concatenate((features, np.zeros_like(features[:, :, :1])), 2))
        check_old = (revisit.base+parts(revisit.x, old).sum(2)).clip(0., 1.)
        checked(np.array_equal(check_old, protected), 'old route')
    return old, scores, path, np.stack(projected, 1), exam


def fit(inputs: tuple, select: np.ndarray) -> dict:
    _, scores, _, proposals, exam = inputs
    response = (exam.bit-exam.base)[select]
    groups = {}
    for j in range(proposals.shape[1]):
        for mode in FIT:
            design = columns(scores[select], proposals[select, j], mode)
            if mode not in groups:
                groups[mode] = Ridge(design.shape[-1])
            groups[mode].add(design, response, proposals.shape[1])
    return {k: v.fit() for k, v in groups.items()}


def predict(inputs: tuple, coef: dict, select: np.ndarray) -> dict:
    _, scores, _, proposals, exam = inputs
    data = {k: [] for k in FIT}
    for j in range(proposals.shape[1]):
        for mode in FIT:
            design = columns(scores[select], proposals[select, j], mode)
            answer = (exam.base[select]+design @ coef[mode]).clip(0., 1.)
            data[mode].append(((answer-exam.bit[select])**2).mean(1))
    return {k: np.stack(v, 1) for k, v in data.items()}


def crossed(inputs: tuple, formula: np.ndarray) -> dict:
    """Reweight every *increment*. Each control reads the same residual states."""
    old, previous, path, _, exam = inputs
    initial = exam.base+formula[0]+previous @ formula[1:5]
    d = old.shape[1]
    full = directions(formula, old, d)[:, :-1]
    cut = directions(formula, np.zeros_like(old), d)[:, :-1]
    step = np.diff(path, axis=1)
    a, b = step*full[:, None], step*cut[:, None]
    la, lb = np.linalg.norm(a, axis=2, keepdims=True), np.linalg.norm(b, axis=2, keepdims=True)
    checked(min(la.min(), lb.min()) > 0, 'zero direction')
    out = {}
    for name, movement in [('full', a), ('cut', b), ('length', b*(la/lb)), ('angle', a*(lb/la))]:
        updates = np.concatenate((np.zeros_like(movement[:, :1]), movement.cumsum(1)), 1)
        score = initial[:, None]+np.einsum('nqd,nkd->nkq', exam.x, updates)
        out[name] = ((score.clip(0., 1.)-exam.bit[:, None])**2).mean(2)
    return out


def out_of_fold(inputs: tuple) -> dict:
    """No customer contributes to its own price calibration prediction."""
    n = len(inputs[0])
    result = {k: np.full((n, 17), np.nan) for k in FIT}
    fold = np.random.default_rng(19230).permutation(n)%3
    for j in range(3):
        trained = fit(inputs, fold != j)
        predictions = predict(inputs, trained, fold == j)
        for key in FIT:
            result[key][fold == j] = predictions[key]
    checked(all(np.isfinite(v).all() for v in result.values()), 'missing calibration')
    return result


def prices(losses: dict, reference: str) -> dict:
    """Freeze one population price per model using donor predictions only."""
    bound = losses[reference][:, -1].mean()+.002
    return {k: next((j for j, loss in enumerate(v.mean(0)) if loss < bound), None)
            for k, v in losses.items()}


def compare(evaluation: dict, costs: dict, name: str, weights: np.ndarray) -> dict:
    result = {}
    for arm, price in costs.items():
        k = 16 if price is None else price
        delta = evaluation[arm][:, k]-evaluation[name][:, -1]
        ci = interval(delta, weights)
        result[arm] = dict(price=k, fallback=price is None, brier=float(evaluation[arm][:, k].mean()),
                           paired=ci, passed=price is not None and ci[-1] < .002)
    return result


def next_block(u: np.ndarray) -> np.ndarray:
    """Window strictly after every event of the first E19 evaluation."""
    primary = after_first(u)
    tested = blocks(primary)
    if len(tested) != 4:
        return primary[:0]
    return primary[primary[:, 3] > tested[-1][-1, 3]]


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'later plan')
    r, g = source()
    early, donors, _ = partitions(r, 1000, 2400)
    _, users, _ = partitions(r)
    train = organize(donors, 19131)
    later = organize([next_block(u) for u in users], 19231)
    checked((train.n, later.n) == (627, 271) and
            train.rows[-1][:, :, 3].max() < later.rows[0][:, :, 3].min(), 'new records')
    x, votes = static_features(early, g)
    n = later.n
    weights = np.random.default_rng(19232).multinomial(n, np.full(n, 1./n), size=5000)/n
    result = dict(plan=LOCK, users=n, passed=later.available, checks=n*12*16)
    for kind in KINDS:
        first = prepared(train, x, votes, kind)
        teacher = out_of_fold(first)
        fixed = {tag: prices(teacher, tag) for tag in ('fresh', 'full')}
        coeff = fit(first, np.ones(train.n, bool))
        second = prepared(later, x, votes, kind)
        losses = predict(second, coeff, np.ones(n, bool))
        interventions = crossed(second, coeff['full'])
        checked(np.allclose(interventions['full'], losses['full'], atol=1.e-12, rtol=0.),
                'increment reconstruction')
        study = {key: compare(losses, fee, key, weights) for key, fee in fixed.items()}
        result[kind] = dict(oof={k: v.mean(0).tolist() for k, v in teacher.items()},
                            brier={k: v.mean(0).tolist() for k, v in losses.items()},
                            interventions={k: interval((v-losses['full']).mean(1), weights)
                                           for k, v in interventions.items()},
                            comparisons={k: interval((v-losses['full']).mean(1), weights)
                                         for k, v in losses.items()}, rates=study,
                            coefficients={k: v.tolist() for k, v in coeff.items()})
        print(kind, fixed, study['fresh']['full'], study['full']['full'])
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
