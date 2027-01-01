"""Post-hoc crossed control on the magnitude and direction of E17 updates."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter
import zipfile

import numpy as np

from experiments.sail_human import (
    DATA, OUT as MAIN, ROOT, Cohort, Snapshot, blank, build, checked, features,
    film_prior, interval, mask, partitions, source, teach,
)

PLAN = ROOT/'analysis/sail_human_angle_plan.md'
LOCK = '086474a52eb182516461d5081ce9ce99655d8faf273c7055c8a5debe8ce45668'
OUT = ROOT/'analysis/results/sail_human_angle.json'


def exchange(direction: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Replace gain norms per trajectory [n,d], preserving orientation and sign."""
    a = np.linalg.norm(direction, axis=1, keepdims=True)
    b = np.linalg.norm(length, axis=1, keepdims=True)
    checked(direction.shape == length.shape and (a > 0.).all() and (b > 0.).all(),
            'gain lengths')
    return direction*(b/a)


def generic(x: np.ndarray, counts: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Static approximation for 24 exposures from the old cohort, no test statistics."""
    moment = x.T @ (x*(counts/counts.sum())[:, None])
    return np.linalg.inv(np.diag(1./var)+24*moment)


def accrue(cov: np.ndarray, rho: np.ndarray, z: np.ndarray, transient: float,
           buy: bool) -> np.ndarray:
    """In-place covariance transport [n,d,d]. Gain computed without current labels."""
    cov[:, -1, :] *= rho[:, None]
    cov[:, :, -1] *= rho[:, None]
    cov[:, -1, -1] += transient*(1.-rho**2)
    v = np.einsum('nij,nj->ni', cov, z)
    gain = v/(1.+(v*z).sum(1, keepdims=True))
    if buy:
        cov -= gain[:, :, None]*v[:, None, :]
    return gain


def replay(data: Cohort, x: np.ndarray, counts: np.ndarray, prior: np.ndarray,
           old: Snapshot) -> tuple[dict, dict, list]:
    params = blank(data.n, x, counts).prior
    prior_cov = np.diag(params)
    diag = np.eye(len(params)-1)*old.cov
    pooled = generic(x, counts, params[:-1])
    filters = {}
    for name, transplant in [('mean', None), ('both', old.cov), ('diag', diag), ('fixed', pooled)]:
        cov = np.tile(prior_cov, (data.n, 1, 1))
        if transplant is not None:
            cov[:, :-1, :-1] = .5*(prior_cov[:-1, :-1]+transplant)
        filters[name] = cov
    names = (*filters, 'length', 'direction')
    mu = np.column_stack((old.mean*2**-.5, np.zeros(data.n)))
    states = {name: mu.copy() for name in names}
    stats = {name: 0. for name in states}
    changes = []
    clock = np.full(data.n, -1, np.int64)
    for j, buy in enumerate(mask(16, 8)):
        r = data.support[:, j]
        rho = np.exp(-(r[:, 3]-clock)/120.)
        clock = r[:, 3]
        z = np.column_stack((x[r[:, 1]], np.ones(data.n)))
        g = {k: accrue(c, rho, z, params[-1], bool(buy)) for k, c in filters.items()}
        for s in states.values():
            s[:, -1] *= rho
        if not buy:
            continue
        g['direction'] = exchange(g['both'], g['mean'])
        g['length'] = exchange(g['mean'], g['both'])
        nu = np.linalg.norm(g['mean'], axis=1)
        nv = np.linalg.norm(g['both'], axis=1)
        angle = np.rad2deg(np.arccos(((g['mean']*g['both']).sum(1)/(nu*nv)).clip(-1., 1.)))
        changes.append(dict(step=j+1, angle=float(data.by_person(angle).mean()),
                            ratio=float(data.by_person(nv/nu).mean())))
        paid = (r[:, 2] >= 5).astype(float)
        for name, s in states.items():
            resid = paid-prior[r[:, 1]]-(s*z).sum(1)
            change = g[name]*resid[:, None]
            s += change
            stats[name] += float(np.linalg.norm(change, axis=1).sum())
    film = data.test[:, :, 1]
    truth = data.test[:, :, 2] >= 5
    lag = data.test[:, :, 3]-clock[:, None]
    checked((lag > 0).all(), 'future')
    losses = {}
    for name, s in states.items():
        p = prior[film]+np.einsum('nkd,nd->nk', x[film], s[:, :-1])
        p += np.exp(-lag/120.)*s[:, -1:]
        losses[name] = data.by_person(((p.clip(0., 1.)-truth)**2).mean(1))
    return losses, stats, changes


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'direction plan')
    records, genres = source()
    old, _, users = partitions(records)
    with zipfile.ZipFile(DATA) as src:
        movies = src.read('ml-1m/movies.dat').decode('latin1').splitlines()
    names = sorted(set(tag for row in movies for tag in row.split('::')[-1].split('|')))
    data, _ = build(users, genres, names)
    base, counts, x, _ = features(old, genres)
    target = film_prior(old, counts, 5)
    snapshot = teach(data, 24, x, base, counts)
    n = int(data.group.max())+1
    weights = np.random.default_rng(17769).multinomial(n, np.full(n, 1./n), size=5000)/n
    tic = perf_counter()
    loss, norms, trace = replay(data, x, counts, target, snapshot)
    elapsed = perf_counter()-tic
    scores = {k: interval(v, weights) for k, v in loss.items()}
    original = json.loads(MAIN.read_text())
    for label, main_arm in [('mean', 'mean'), ('both', 'h24_k8')]:
        checked(np.allclose(scores[label], original['methods'][main_arm]['scores']['brier'],
                            atol=1e-12, rtol=0.), 'main result mismatch')
    contrasts = {a+'-'+b: interval(loss[a]-loss[b], weights) for a, b in (
        ('both', 'mean'), ('both', 'length'), ('both', 'direction'), ('both', 'diag'),
        ('both', 'fixed'), ('direction', 'mean'), ('length', 'mean'), ('fixed', 'mean'))}
    contrasts['interaction'] = interval(
        loss['both']-loss['direction']-loss['length']+loss['mean'], weights)
    result = dict(plan=LOCK, paths=data.n, people=n, scores=scores, contrasts=contrasts,
                  changes=trace, total_norms=norms, seconds=elapsed)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(scores, contrasts, trace)


if __name__ == '__main__':
    main()
