"""E14 post-hoc factorial replay of the same paid updates with gain-norm controls."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.buoy_natural import (
    ARCHIVE, BASE, ROOT, Phase, batches, bootstrap, embedding, interval, marks, partitions,
    popularity, readout, source,
)
from experiments.buoy_natural_followup import OUT as ORIGINAL
from mqr.studies.buoy_natural import State, adapt, allowance
from mqr.studies.harbor_natural import checked, diagonal

PLAN = ROOT/"analysis/buoy_natural_direction.md"
LOCK = "cf4a3b00756def70ad86b9010885fc2a8f50de5a320fb6852fdedccee6fa597f"
OUT = ROOT/"analysis/results/buoy_natural_direction.json"
ARMS = ("full", "forget_cov", "old_size", "old_direction", "step_match")


def replay(past: State, start: dict, support: np.ndarray, params: tuple) -> tuple:
    """Run one phase, using the reference update length only after each paid rating."""
    n, d = past.mean.shape
    means = {k: m.copy() for k, m in start.items()}
    initial = np.r_[diagonal(d-1, params), params[3]]
    covs = [past.cov.copy(), np.tile(np.diag(initial), (n, 1, 1))]
    before = past.clock
    stats = {name: dict(path=0., nonzero=0) for name in ARMS}
    cosine = error = 0.
    for j in range(8):
        row = support[:, j]
        dt = row[:, -3]-before
        checked((dt >= 0).all() and (j or (dt > 0).all()), "ordered support")
        before = row[:, -3]
        rho = np.exp(-dt/params[-1])
        z = np.column_stack((row[:, :-3], np.ones(n)))
        gains = []
        for cov in covs:
            cov[:, -1, :] *= rho[:, None]
            cov[:, :, -1] *= rho[:, None]
            cov[:, -1, -1] += params[3]*(1-rho**2)
            v = np.einsum("nij,nj->ni", cov, z)
            gain = v/(1+np.sum(v*z, axis=1))[:, None]
            cov -= (gain*row[:, -1:])[:, :, None]*v[:, None, :]
            gains.append(gain)
        g, h = gains
        a, b = (np.linalg.norm(w, axis=1, keepdims=True) for w in gains)
        checked((a > 0).all() and (b > 0).all(), "nonzero gain")
        cosine += float(np.sum((g/a)*(h/b)*row[:, -1:]))
        ref = None
        for name, gain in zip(ARMS, (g, h, a*(h/b), b*(g/a), h/b), strict=True):
            m = means[name]
            m[:, -1] *= rho
            residual = (row[:, -2]-np.sum(m*z, axis=1))[:, None]*row[:, -1:]
            step = gain*(np.sign(residual)*ref if name == "step_match" else residual)
            norm = np.linalg.norm(step, axis=1, keepdims=True)
            if name == "full":
                ref = norm
            if name == "step_match":
                error = max(error, float(np.max(np.abs(norm-ref))))
            m += step
            stats[name]["path"] += float(norm.sum())
            stats[name]["nonzero"] += int((norm > 0).sum())
    return State(means["full"], covs[0], before.copy()), means, stats, cosine, error


def evaluate(phases: list[Phase], prior: np.ndarray, x: np.ndarray,
             counts: np.ndarray) -> dict:
    n = len(phases[-1].y)
    second = x.T @ (x*(counts/counts.sum())[:, None])
    past = None
    for p in phases[:6]:
        paid = marks(p, x, prior, np.ones_like(p.y, bool))
        past, _ = adapt(paid, BASE, past)
    means = {k: past.mean for k in ARMS}
    logs, risks = [], {k: [] for k in ARMS}
    total = 0
    cosine = err = 0.
    for p in phases[6:]:
        k, _ = allowance(past, second, BASE)
        paid = marks(p, x, prior, np.arange(8)[None, :] >= 8-k[:, None])
        expected, _ = adapt(paid, BASE, past)
        alt, _ = adapt(paid, BASE, State(means["forget_cov"], past.cov, past.clock), "cov")
        past, means, stats, c, e = replay(past, means, paid, BASE)
        checked(np.allclose(past.mean, expected.mean, rtol=0, atol=1.e-12)
                and np.allclose(past.cov, expected.cov, rtol=0, atol=1.e-12)
                and np.allclose(means["forget_cov"], alt.mean, rtol=0, atol=1.e-12),
                "intervention failed baseline identity")
        total += int(k.sum())
        cosine += c
        err = max(err, e)
        for name in ARMS:
            score = readout(State(means[name], past.cov, past.clock), p, prior, x, BASE)
            risks[name].append(((score-p.outcome)**2).mean(1))
            stats[name]["brier"] = float(risks[name][-1].mean())
        logs.append(stats)
    weights = bootstrap(n)
    risk = {name: np.mean(loss, axis=0) for name, loss in risks.items()}
    scores = {name: dict(brier=interval(values, weights),
                         mean_path=sum(r[name]["path"] for r in logs)/n,
                         steps=sum(r[name]["nonzero"] for r in logs)) for name, values in risk.items()}
    diffs = [(a, b) for a, b in (("full", "old_size"), ("full", "step_match"),
                                 ("old_direction", "forget_cov"), ("full", "old_direction"),
                                 ("old_size", "forget_cov"))]
    paired = {a+"-"+b: interval(risk[a]-risk[b], weights) for a, b in diffs}
    checked(err < 1.e-12, "matched step lengths")
    return dict(users=n, paid=total, mean_cosine=cosine/total, max_length_error=err, phases=logs,
                scores=scores, paired=paired)


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "intervention plan")
    records, genres = source()
    old, _, later = partitions(records)
    _, prior, _, counts = popularity(old, len(genres), 10)
    x = embedding(old, genres, prior, counts)
    stream = batches(later, 12)
    n = len(stream[-1].y)
    phases = [Phase(p.movies[:n], p.time[:n], p.y[:n], p.target[:n], p.after[:n], p.outcome[:n])
              for p in stream]
    report = evaluate(phases, prior, x, counts)
    ref = json.loads(ORIGINAL.read_text())
    checked(n == ref["users"] and report["paid"] == ref["paid"]["adaptive"], "reference population")
    for j, arm in enumerate(report["phases"]):
        for test, orig in (("full", "adaptive"), ("forget_cov", "forget_cov")):
            checked(abs(arm[test]["brier"]-ref["logs"][j]["risk"][orig]) < 1.e-12,
                    "archived phase prediction")
    report.update(data=ARCHIVE, plan=LOCK, bootstrap=[18154, 5000],
                  scripts={str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__), ROOT/"mqr/studies/buoy_natural.py",
                                     ROOT/"experiments/buoy_natural.py", ORIGINAL)})
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["mean_cosine"], report["max_length_error"], report["scores"], report["paired"])


if __name__ == "__main__":
    main()
