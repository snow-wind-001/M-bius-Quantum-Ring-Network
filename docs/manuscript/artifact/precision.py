"""Post hoc terminal-storage sensitivity on the original one-update board probes.

Run from the experiment or extracted supplement root with PYTHONPATH=. and
python3 path/to/precision.py. The baseline is checked against go22_visits.json.
Only a single final state store is perturbed and rounded. Training, attenuation,
basis synthesis, the signed decoder and the readout all use float64.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from statistics import mean

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import torch

from analysis.go22_geometry import columns
from analysis.go22_visits import DELAYS, SEEDS, TASKS, Student, labels, make_batch, observe, update

OUT = Path(__file__).resolve().parent / "results" / "precision.json"
REFERENCE = Path("analysis/results/go22_visits.json")
ARMS = ("fixed", "decay", "compensated")
STORE = ("float64", "float32", "float16", "int8")
EPS = (0., .001, .005, .01, .02)
NOISE_SEED = 830000
F = columns("fourier", 6)


def fit(seed: int) -> tuple:
    """Match the original probe draws, using a fresh model per task and encoder."""
    base = seed * 1000 + 500
    gen = torch.Generator().manual_seed(base)
    moves = make_batch(base, 512, sealed=True)
    exams = moves[torch.arange(0, 512, 4) + torch.randint(4, (128,), generator=gen)]
    test = observe(exams, torch.zeros(128, dtype=torch.long))
    teachers, weights = [], {arm: [] for arm in ARMS}
    for k, task in enumerate(TASKS, 1):
        a, n = task[:2]
        second = (1-a, (SEEDS.index(seed)+n+a) % 6) if len(task) == 2 else task[2:]
        moves = make_batch(base+k, 16, targets=((a, n), second))
        delay = torch.randint(16, (4,), generator=gen).repeat_interleave(4)
        train = observe(moves, torch.zeros(16, dtype=torch.long), delay)
        y = labels(moves, task)
        teachers.append(labels(exams, task))
        for arm in ARMS:
            model = Student(arm)
            step = update(model, train, y, guard=None)
            assert model.routes[0] == 0
            assert step["accepted"] == bool(model.weights[0].any())
            assert not model.theta.any() and not model.bias.any()
            weights[arm].append(model.weights[0].clone())
    return test, torch.stack(teachers, dim=1), {a: torch.stack(w).T for a, w in weights.items()}


def store(state: torch.Tensor, mode: str) -> torch.Tensor:
    """One round trip. Signed int8 uses codes -127..127 on a common [-3,3] range."""
    if mode == "int8":
        assert state.abs().max() < 3.
        return (state * (127 / 3)).round().to(torch.int8).double() * (3 / 127)
    return state.to(getattr(torch, mode)).double()


def metrics(logit: torch.Tensor, target: torch.Tensor) -> dict:
    """Apply the original probe criteria separately to singleton and product queries."""
    result = {}
    for key, block in (("single", slice(None, 12)), ("pair", slice(12, None))):
        f, y = logit[:, block], target[:, block]
        signed = f * y
        tied = signed.abs() <= 1e-12
        result[key] = dict(
            accuracy=float(((f > 0) == (y > 0)).double().mean()),
            tie_half_accuracy=float(((signed > 1e-12).double() + .5*tied).mean()),
            signed_logit=float(signed.mean()), near_zero=float(tied.double().mean()))
    return result


def probe(seed: int, reference: dict) -> list[dict]:
    """Use a common terminal perturbation per test row across all arms and delays."""
    test, gold, weights = fit(seed)
    rng = torch.Generator().manual_seed(NOISE_SEED + seed)
    noise = 2 * torch.rand(test.signs.shape, dtype=torch.float64, generator=rng) - 1
    out = []
    for arm in ARMS:
        for kind, idx in (("single", slice(None, 12)), ("pair", slice(12, None))):
            active = int((weights[arm][:, idx] != 0).any(0).sum())
            assert active == reference[arm][kind]["by_seed"][str(seed)]["accepted"]
        rho = 1. if arm == "fixed" else .97
        for t, d in enumerate(DELAYS):
            # State storage is evaluated in the physical planar coordinates.
            exact = test.signs * rho ** (test.ages.double() + d)
            physical = exact @ F.T
            for eps in EPS:
                distorted = physical + eps * noise
                for mode in STORE:
                    stored = store(distorted, mode)
                    decoded = stored @ F
                    max_dev = float((decoded - exact).abs().max())
                    rounding = float((stored - distorted).abs().max())
                    # Orthonormal columns have L1 norm at most sqrt(6).
                    upper = math.sqrt(6)*(eps + rounding)
                    assert max_dev <= upper + 1e-12
                    sign_error = float((decoded.sign() != test.signs).double().mean())
                    if upper + 1e-12 < float(exact.abs().min()):
                        assert sign_error == 0.
                    if arm == "compensated":
                        decoded = decoded.sign()
                    if arm == "decay":
                        decoded = decoded / (.97 ** 32)
                    pair = decoded[:, 0, :, None] * decoded[:, 1, None, :]
                    design = torch.cat((decoded.flatten(1), pair.flatten(1)), dim=1)
                    scores = metrics(design @ weights[arm], gold)
                    if mode == "float64" and eps == 0:
                        for k, row in scores.items():
                            baseline = reference[arm][k]["by_seed"][str(seed)]
                            for field in ("signed_logit", "tie_half_accuracy", "near_zero"):
                                assert abs(row[field] - baseline[field][t]) < 1e-12
                    out.append(dict(arm=arm, delay=d, eps=eps, mode=mode,
                                    sign_error=sign_error, max_dev=max_dev, bound=upper, **scores))
    return out


def run() -> dict:
    """Report equal-weight means and every contributing seed."""
    torch.set_num_threads(1)
    src = json.loads(REFERENCE.read_text())
    assert list(DELAYS) == src["delays"] and list(SEEDS) == src["seeds"]
    torch.testing.assert_close(F.T @ F, torch.eye(6, dtype=F.dtype), atol=1e-12, rtol=0.)
    records = [probe(seed, src["by_arm"]) for seed in SEEDS]
    summary = []
    for group in zip(*records, strict=True):
        row = {k: group[0][k] for k in ("arm", "delay", "eps", "mode")}
        assert all(all(r[k] == v for k, v in row.items()) for r in group)
        for k in ("single", "pair"):
            row[k] = {m: mean(r[k][m] for r in group) for m in group[0][k]}
        row.update(sign_error=mean(r["sign_error"] for r in group),
                   max_dev=max(r["max_dev"] for r in group), bound=max(r["bound"] for r in group))
        summary.append(row)
    return dict(
        protocol="Terminal planar state plus uniform noise, one store, double-precision synthesis.",
        convention="Use tie_half_accuracy. Strict-sign accuracy is sensitive to rounding at ties.",
        noise="Common draw U[-eps,eps] per state element, same across tasks, formats, arms and delays.",
        int8="Nearest multiple of 3/127. No clipping. State elements remain inside [-3,3].",
        bounds="sqrt(6) times eps plus the maximum round-trip error, summed before multiplication.",
        checks="Unperturbed float64 half-credit accuracy, tie rate and mean margins agree to 1e-12.",
        seeds=list(SEEDS), noise_seed_offset=NOISE_SEED, fits=len(SEEDS)*len(TASKS)*len(ARMS),
        accepted={a: {k: src["by_arm"][a][k]["accepted"] for k in ("single", "pair")} for a in ARMS},
        panel_size_per_seed=128, source="go22_visits.json", summary=summary,
        per_seed={s: rows for s, rows in zip(SEEDS, records)})


if __name__ == "__main__":
    result = run()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False)+"\n")
    for row in result["summary"]:
        if row["eps"] in (0., .01) and row["delay"] == 127:
            print(row["arm"], row["mode"], row["eps"], "pair", row["pair"]["tie_half_accuracy"],
                  "single", row["single"]["tie_half_accuracy"], "sign errors", row["sign_error"])
