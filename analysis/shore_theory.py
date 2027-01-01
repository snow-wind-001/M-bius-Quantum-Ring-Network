"""E19 audit. Exact finite mixtures, protected minimum-norm writes and paired worlds."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np

from analysis.sail_theory import MASKS, PAIR, opening, probe
from mqr.studies.shore_agent import Skill, direction, library
from mqr.studies.shore_route import Opinion, Routed

OUT = Path(__file__).resolve().parent/'results/shore_theory.json'


def brute(skill: Skill, mixture: np.ndarray) -> tuple:
    """Enumerate 8^k assignments independently of the factored posterior code."""
    indices = np.flatnonzero(skill.wins.any(1))
    if len(indices) > 4:
        raise ValueError('Audit only small supports')
    priors = [.92*np.eye(8)[m]+.01 for m in skill.maps] + [np.full((8, 8), .125)]
    total = np.zeros((8, 8))
    mass = np.zeros(len(priors))
    for a in product(range(8), repeat=len(indices)):
        ids = np.array(a, dtype=int)
        likelihood = (47./3)**float(skill.wins[indices, ids].sum())
        for m, prior in enumerate(priors):
            w = likelihood*prior[indices, ids].prod()
            mass[m] += w
            conditioned = prior.copy()
            conditioned[indices] = np.eye(8)[ids]
            total += mixture[m]*w*conditioned
    return total/(mass@mixture), mass*mixture/(mass@mixture), mass/mass[-1]


def posterior_check() -> dict:
    """The disagreement likelihood must score every candidate, including fallback."""
    old = [('a', np.array([1, 1, 4, 2, 7, 3, 6, 0])), ('b', np.arange(7, -1, -1))]
    count = len(library(old)[0])
    rng = np.random.default_rng(19079)
    policies = rng.random((4, count+1))
    policies /= policies.sum(1, keepdims=True)
    trust = np.array([.08, .02, .6, .3])
    errors = []
    for method in (Skill, Opinion):
        task = method.begin(old, 2)
        if method is Opinion:
            task.configure(policies, trust)
            mixture = trust@policies
        else:
            mixture = np.array([.5/count]*count+[.5])
        for i, m, y in ((0, 1, 1), (0, 5, 0), (2, 4, 1), (6, 7, 1), (2, 1, 0)):
            task.wins[i] += [(probe(m) >> (2*j) & 1) == y for j in range(8)]
        truth, weights, mass = brute(task, mixture)
        x, p = task.posterior()
        err = 0. if method is Skill else np.max(abs(task.evidence()-policies@mass))
        errors.append([float(np.max(abs(truth-x))), float(np.max(abs(p-weights))), float(err)])
    if np.max(errors)>1.e-11:
        raise ArithmeticError('Mixture does not match direct enumeration')
    return dict(components=count+1, assignments=512, errors=errors)


def protected() -> dict:
    """A direct constrained least-squares oracle and a controlled angular limit."""
    rng = np.random.default_rng(195096)
    rows = rng.normal(size=(15, 64))
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    target = rng.normal(size=64)
    u = direction(rows[-1], rows[:-1])
    oracle = np.linalg.lstsq(rows, np.eye(15)[:, -1], rcond=None)[0]
    write = np.outer(target, u)
    estimates = []
    for eps in (.1, .01, .001, .0001, .00001):
        key = np.zeros(64)
        key[:2] = (np.sqrt(1-eps**2), eps)
        try:
            length = float(np.linalg.norm(direction(key, np.eye(64)[:1])))
        except ValueError:
            length = None
        estimates.append([eps, length])
    return dict(least_squares_gap=float(abs(oracle-u).max()),
                old_leak=float(abs(write@rows[:-1].T).max()),
                new_gap=float(abs(write@rows[-1]-target).max()), near=estimates)


def observe(agent: Routed, n: int, i: int, m: int, target: int) -> bool:
    """One reset legal Go position. The learner only receives its requested verdict."""
    agent.clear_board()
    for point in opening(m):
        agent.observe(point)
    move = agent.offer(str(n), np.eye(64)[n], i, False, PAIR)
    # Independent teacher using horizontal distance from the left and right edge.
    gold = int(opening(m)[-1-target] % 10 > 4)
    agent.settle(move.choice == gold if move.buy else None)
    return move.buy


def frozen_actions(agent: Routed) -> list[int]:
    """Same parity menu for each unqueried row, on independent copies with no settlement."""
    actions = []
    for i in range(1, 8):
        snapshot = deepcopy(agent)
        snapshot.clear_board()
        for point in opening(1):
            snapshot.observe(point)
        actions.append(snapshot.offer('2', np.eye(64)[2], i, False, PAIR).choice)
    return actions


def paired_worlds(rule: str = 'dense') -> dict:
    """One useful and one harmful generalization with exactly the same available data."""
    agent = Routed(rule)
    for n in range(2):
        for i, m in product(range(8), MASKS[:7]):
            observe(agent, n, i, m, i if n == 0 else 7-i)
    fees = agent.paid
    old = [agent.read(str(n)) for n in range(2)]
    agent.activate('2', np.eye(64)[2])
    task = agent.book['2']
    if not isinstance(task, Opinion):
        raise ValueError('Expected adaptive source weighting')
    p = agent.read('2')
    first_choices = frozen_actions(agent)
    before = agent.weights.copy()
    weights = task.posterior()[1]
    priors = np.stack([.92*np.eye(8)[m]+.01 for m in task.maps] + [np.full((8, 8), .125)])
    # The first observation asks about index zero. Even output indices favor left.
    favors = np.array([1, 0]*4)
    prob = float(p[0]@favors)
    joint = np.einsum('m,mja,m->ja', weights, priors, priors[:, 0]@favors)
    joint[0] = p[0]*favors
    covariance = joint-p*prob
    predicted = p+.88*covariance/(.06+.88*prob)
    if not observe(agent, 2, 0, 1, 0):
        raise AssertionError('First observation must be requested')
    q = agent.read('2')
    last_choices = frozen_actions(agent)
    target = np.arange(8)
    exception = np.arange(7, -1, -1)
    exception[0] = 0
    gains = {key: [int((x[1:].argmax(1) == y[1:]).sum()) for x in (p, q)]
             for key, y in [('identity', target), ('one_exception', exception)]}
    w = agent.weights-before
    return dict(old_purchases=fees, new_purchases=agent.paid-fees,
                old_drift=max(float(abs(agent.read(str(n))-old[n]).max()) for n in range(2)),
                pre_weights=weights.tolist(), post_weights=task.posterior()[1].tolist(),
                trusts=agent.trust, pre=p[0].tolist(), post=q[0].tolist(),
                actions=[first_choices, last_choices],
                action_flips=sum(x != y for x,y in zip(first_choices,last_choices,strict=True)),
                before=p.argmax(1).tolist(), after=q.argmax(1).tolist(),
                min_gap_before=float(np.diff(np.sort(p)[:, -2:], axis=1).min()),
                min_gap_after=float(np.diff(np.sort(q)[:, -2:], axis=1).min()),
                untouched=sum(int(n == 0) for n in task.receipts), gains=gains,
                cross_l1=float(abs(q[1:]-p[1:]).sum()), rank=int(np.linalg.matrix_rank(w)),
                covariance_gap=float(abs(q-predicted).max()))


def routing_check() -> dict:
    """Independent replay of the trust recursion, including its one-time evidence rule."""
    a = Routed('sparse')
    logs = np.zeros(4)
    errors, sizes = [], []
    for n in range(12):
        a.activate(str(n), np.eye(64)[n])
        if n > 1:
            previous = a.book[str(n-1)]
            logs = .8*logs+np.log(previous.evidence())
            predicted = np.exp(logs-logs.max())
            predicted /= predicted.sum()
            errors.append(float(abs(predicted-np.array(a.trust[-1])).max()))
        if n:
            task = a.book[str(n)]
            sizes.append(len(set(w for path in task.source for w in path)))
        for i in range(8):
            observe(a, n, i, MASKS[(n+i)%8], (i+n)%8)
    previous = a.logs.copy()
    a.activate('1', np.eye(64)[1])
    observe(a, 1, 0, 4, 5)
    a.activate('11', np.eye(64)[11])
    return dict(trust_error=max(errors), sources=sizes, registered=len(a.names),
                revisit_log_difference=float(abs(a.logs-previous).max()))


def report() -> dict:
    return dict(posterior=posterior_check(), projection=protected(), worlds=paired_worlds(),
                sparse=paired_worlds('sparse'), route=routing_check())


if __name__ == '__main__':
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report(), indent=2, allow_nan=False)+'\n')
