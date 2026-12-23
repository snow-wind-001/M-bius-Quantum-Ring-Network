"""Independent float64 checks for Go22's local clocks, memory rank and readout limit.

With q(k) = R^k e, q(i)ᵀq(j) is the average cosine of (i-j) times the
three positive odd frequencies below π. Summing over their six conjugate
roots of -1 gives zero for 0 < |i-j| < 6 and q(k+6) = -q(k).
Thus F = [q(5), ..., q(0)] is orthogonal. Fᵀ maps the memory to six real
coordinates in chronological order. FᵀRF shifts these left and sends the
oldest to the newest with a minus sign. It agrees with a zero-initialized
FIFO for six writes only. Per-ply scalar attenuation commutes with F.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path

import torch

DTYPE = torch.float64
FREQUENCIES = {
    "fourier": tuple((2 * j + 1) * math.pi / 6 for j in range(3)),
    "repeated": (math.pi / 5,) * 3,
}
DELAYS = (0, 16, 64, 127)
TOL = 1e-11


def schedules() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Enumerate [924,12] addresses, [924,2,6] write plies, and odd inversion flags."""
    orders, times, odd = [], [], []
    for right in combinations(range(12), 6):
        left = [p for p in range(12) if p not in right]
        orders.append([int(p in right) for p in range(12)])
        times.append([[4 * p for p in region] for region in (left, right)])
        odd.append(bool(sum(r < l for r in right for l in left) % 2))
    return torch.tensor(orders), torch.tensor(times), torch.tensor(odd)


def transition(kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a real [6,6] local rotation R and unit write vector e."""
    planes = []
    for w in FREQUENCIES[kind]:
        c, s = math.cos(w), math.sin(w)
        planes.append(torch.tensor([[c, -s], [s, c]], dtype=DTYPE))
    write = torch.tensor([1.0, 0.0] * 3, dtype=DTYPE) / math.sqrt(3)
    return torch.block_diag(*planes), write


def columns(kind: str, n: int) -> torch.Tensor:
    """Unroll n local writes analytically into [6,n] chronological columns."""
    if kind == "register":
        return torch.eye(max(6, n), dtype=DTYPE)[-6:, -n:]
    angle = torch.tensor(FREQUENCIES[kind], dtype=DTYPE)[:, None] * torch.arange(n - 1, -1, -1)
    return torch.stack((angle.cos(), angle.sin()), 1).reshape(6, n) / math.sqrt(3)


def _block_diagonal(local: torch.Tensor) -> torch.Tensor:
    matrices = local.new_zeros(len(local), 12, 12)
    matrices[:, :6, :6] = local[:, 0]
    matrices[:, 6:, 6:] = local[:, 1]
    return matrices


def simulate(order: torch.Tensor, kind: str, rho: float) -> dict[int, torch.Tensor]:
    """Advance all twelve basis impulses together, one physical ply at a time."""
    rotation, write = transition(kind)
    row = torch.arange(len(order))
    count = torch.zeros(len(order), 2, dtype=torch.long)
    local = torch.zeros(len(order), 2, 6, 6, dtype=DTYPE)
    snapshots = {}
    for ply in range(56 + max(DELAYS)):
        local.mul_(rho)
        if ply < 48 and ply % 4 == 0:
            address = order[:, ply // 4]
            local[row, address] = rotation @ local[row, address]
            local[row, address, :, count[row, address]] += write
            count[row, address] += 1
        if ply - 55 in DELAYS:
            snapshots[ply - 55] = _block_diagonal(local)
    assert (count == 6).all()
    return snapshots


def _spectrum(singular: torch.Tensor) -> dict:
    rank = (singular > TOL).sum(1)
    return dict(
        count=len(rank), min_rank=int(rank.min()), max_rank=int(rank.max()),
        min_singular=float(singular[:, -1].min()), max_singular=float(singular[:, 0].max()),
        min_nonzero=float(singular[singular > TOL].min()),
    )


def audit_schedules() -> dict:
    """Compare simulated and analytical [924,12,12] input-state maps for each delay."""
    order, times, odd = schedules()
    rows = []
    for kind, rho in product(FREQUENCIES, (1.0, 0.97)):
        for delay, actual in simulate(order, kind, rho).items():
            weights = rho ** (55 + delay - times).to(DTYPE)
            expected = _block_diagonal(columns(kind, 6) * weights.unsqueeze(2))
            error = float((expected - actual).abs().max())
            assert error < TOL
            sv = torch.linalg.svdvals(actual)
            assert ((sv > TOL).sum(1) == (12 if kind == "fourier" else 4)).all()
            if kind == "fourier":
                theoretical = weights.flatten(1).sort(1, descending=True).values
                torch.testing.assert_close(sv, theoretical, atol=TOL, rtol=0.0)
            rows.append(dict(
                kind=kind, rho=rho, delay=delay, max_error=error,
                teaching=_spectrum(sv[~odd]), sealed=_spectrum(sv[odd]),
            ))
    return dict(schedules=len(order), rank_tolerance=TOL, rows=rows)


def capacity() -> dict:
    """Audit rank, absolute overlaps among nonzero columns, and explicit aliases."""
    records = {}
    for kind in (*FREQUENCIES, "register"):
        records[kind] = {}
        for n in (6, 7, 12, 13):
            matrix = columns(kind, n)
            kept = matrix.norm(dim=0) > TOL
            live = matrix[:, kept]
            gram = live.T @ live
            gram.fill_diagonal_(0.0)
            records[kind][str(n)] = dict(
                rank=int(torch.linalg.matrix_rank(matrix, atol=TOL, rtol=0.0)),
                discarded=int((~kept).sum()), max_abs_overlap=float(gram.abs().max()),
                first_last_dot=float(matrix[:, 0] @ matrix[:, -1]),
            )
    f = columns("fourier", 6)
    rotation, write = transition("fourier")
    shift = torch.eye(6, dtype=DTYPE).roll(-1, dims=0)
    shift[-1, 0] = -1.0
    errors = dict(
        gram=float((f.T @ f - torch.eye(6)).abs().max()),
        signed_shift=float((f.T @ rotation @ f - shift).abs().max()),
        write=float((f.T @ write - torch.eye(6)[-1]).abs().max()),
        anti_period_6=float((torch.linalg.matrix_power(rotation, 6) + torch.eye(6)).abs().max()),
        period_12=float((torch.linalg.matrix_power(rotation, 12) - torch.eye(6)).abs().max()),
    )
    assert max(errors.values()) < TOL
    words = torch.tensor([[1, 1, -1, 1, -1, 1, 1], [-1, 1, -1, 1, -1, 1, -1]], dtype=DTYPE)
    distances = {k: float((columns(k, 7) @ (words[0] - words[1])).norm()) for k in records}
    assert distances["fourier"] < TOL and distances["register"] == 2
    return dict(
        capacity=records, basis_errors=errors,
        collision=dict(rho=1.0, words=words.int().tolist(), state_distances=distances),
    )


def threshold_bound(labels: str = "ABCD") -> dict:
    """Oracle Hamming fit with one shared score and separately ordered fixed offsets.

    Distinct letters are uniform independent bits of a single canonical input.
    Repeated letters share the correct answer but can have different thresholds.
    The oracle fixes a threshold order, then freely chooses the best interval
    per word. This is an upper bound even if the score is nonlinear.
    """
    width = len(labels)
    independent = list(dict.fromkeys(labels))
    words = [
        [values[independent.index(k)] for k in labels]
        for values in product((0, 1), repeat=len(independent))
    ]
    total = width * len(words)
    hits = -1
    order_counts = Counter()
    for order in permutations(range(width)):
        nested = [[int(order.index(j) < i) for j in range(width)] for i in range(width + 1)]
        fit = []
        for word in words:
            errors = [sum(a != b for a, b in zip(word, action)) for action in nested]
            fit.append(dict(word=word, interval=errors.index(min(errors)), errors=min(errors)))
        score = total - sum(item["errors"] for item in fit)
        order_counts[score] += 1
        if score > hits:
            hits, best_order, predictions, best = score, order, nested, fit
    counts = Counter(item["errors"] for item in best)
    return dict(
        uniform_independent_bits=independent, target_pattern=labels, threshold_order=best_order,
        orders_by_hits={str(k): v for k, v in sorted(order_counts.items())},
        correct_bits=hits, total_bits=total, accuracy=hits / total, all_correct=counts[0] / len(best),
        distances={str(k): v for k, v in sorted(counts.items())}, predictions=predictions, words=best,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = {
        **audit_schedules(), **capacity(),
        "canonical_scalar_bound": threshold_bound("ACD"),
        "raw_scalar_bound": threshold_bound("AACD"),
        "four_independent_scalar_bound": threshold_bound("ABCD"),
    }
    target = Path(__file__).resolve().parent / "results" / "go22_geometry.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Checked {len(report['rows']) * report['schedules']} impulse matrices. Saved {target}")
