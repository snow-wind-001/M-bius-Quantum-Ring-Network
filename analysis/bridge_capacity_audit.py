"""Post hoc exact symbol counts and floating-point diagnostics for E2 and E4.

Use OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1.
No training, model checkpoints, external inputs or random sampling.
"""
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


OUT = Path(__file__).resolve().parent / "results/bridge_capacity_audit.json"
OFFSETS = {"base": 0, "pi_over_12": 2, "pi_over_8": 3}  # powers of exp(i*pi/24)
MODES = ("state_only", "half_coeff_fused", "half_dot_then_add",
         "half_each_op", "numpy_half_matmul")


def angles(t: int) -> np.ndarray:
    """Three rotation angles with common offset t*pi/24."""
    return np.arange(1, 6, 2) * np.pi/6 + t*np.pi/24


def write_matrix(t: int, n: int = 12) -> np.ndarray:
    """Closed-form write matrix [6,n] in chronological order."""
    phase = angles(t)[:, None] * np.arange(n-1, -1, -1)
    return np.stack((np.cos(phase), np.sin(phase)), axis=1).reshape(6, n) / np.sqrt(3)


def common_degree(t: int) -> tuple[list[int], int]:
    """Orders divide 48. Here each distinct pair is (2^k,3*2^k)."""
    orders = sorted({48 // math.gcd(48, j+t) for j in (4, 12, 20)})
    a, b = orders
    assert b == 3*a and a & (a-1) == 0
    k = a // 2
    # Phi_(2k)(x) = 1 + x^k and Phi_(6k)(x) = 1 - x^k + x^(2k).
    p = [1] + [0]*(k-1) + [1]
    q = [1] + [0]*(k-1) + [-1] + [0]*(k-1) + [1]
    assert np.convolve(p, q).tolist() == [1] + [0]*(3*k-1) + [1]
    return orders, 3*k


def integer_keys(words: np.ndarray, degree: int) -> np.ndarray:
    """Integer remainder coefficients modulo x^degree+1, in ascending powers."""
    cols = np.zeros((len(words), degree), np.int16)
    for power, col in enumerate(words[:, ::-1].T):
        cols[:, power % degree] += (-1)**(power // degree) * col
    return cols


def radical_bounds(t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outward integer intervals, scaled by 10^12, and a proposed minimizing vector."""
    s = 10**12
    a = math.isqrt(2*s*s)
    if t == 0:
        return np.array([s]), np.array([s]), np.array([3])
    if t == 2:
        b = math.isqrt(6*s*s)
        return np.array([s, a, b]), np.array([s, a+1, b+1]), np.array([27, -12, -4])
    assert t == 3
    lo = [s, a, math.isqrt(2*s*s-(a+1)*s), math.isqrt(2*s*s+a*s)]
    hi = [s, a+1, math.isqrt(2*s*s-a*s)+1, math.isqrt(2*s*s+(a+1)*s)+1]
    return np.array(lo), np.array(hi), np.array([18, -6, -7, -2])


def radical_coeff(delta: np.ndarray, t: int) -> np.ndarray:
    """Integer coefficients of 3/4 times the squared distance ||2 M delta||^2."""
    c = {k: (delta[:, :12-k] * delta[:, k:]).sum(axis=1, dtype=np.int64)
         for k in (0, 1, 3, 5, 6, 7, 9, 11)}
    if t == 0:
        return (3*c[0]-6*c[6])[:, None]
    if t == 2:
        return np.column_stack((3*c[0], c[1]-c[3]-c[5]+c[7]+c[9]-c[11],
                                -c[1]-c[5]+c[7]+c[11]))
    assert t == 3
    return np.column_stack((3*c[0], 3*c[6], -2*c[1]+2*c[7]-c[9],
                            -c[3]-2*c[5]-2*c[11]))


def separation(t: int, degree: int) -> dict:
    """Search all 3^12-1 signed differences. Count exact zeros by integer remainders."""
    matrix = write_matrix(t)
    best, zeros, witness = math.inf, 0, []
    lo, hi, proposed = radical_bounds(t)
    proposed_upper = int(np.maximum(proposed*lo, proposed*hi).sum())
    smallest_other, attained = 10**18, 0
    for start in range(0, 3**12, 16384):
        code = np.arange(start, min(start+16384, 3**12))
        digits = ((code[:, None] // (3**np.arange(12))) % 3 - 1).astype(np.int16)
        digits = digits[np.any(digits, axis=1)]
        nonzero = np.any(integer_keys(digits, degree), axis=1)
        zeros += int((~nonzero).sum())
        delta = digits[nonzero]
        if len(delta):
            dist = np.linalg.norm((2*delta) @ matrix.T, axis=1)
            coeff = radical_coeff(delta, t)
            assert np.abs(coeff).max() < 128  # dot products bounded below 2*10^15
            low = np.minimum(coeff*lo, coeff*hi).sum(1)
            high = np.maximum(coeff*lo, coeff*hi).sum(1)
            assert (low > 0).all()
            scaled = .75 * dist**2 * 10**12
            assert ((scaled >= low-2) & (scaled <= high+2)).all()
            match = (coeff == proposed).all(1)
            attained += int(match.sum())
            if (~match).any():
                smallest_other = min(smallest_other, int(low[~match].min()))
            j = int(dist.argmin())
            if dist[j] < best:
                best, witness = float(dist[j]), delta[j].tolist()
    assert attained > 0 and smallest_other > proposed_upper
    assert radical_coeff(np.array([witness]), t)[0].tolist() == proposed.tolist()
    return dict(minimum_3d2_over_4_coeff=proposed.tolist(), minimizing_differences=attained,
                interval_scale=10**12, minimum_upper=proposed_upper,
                other_vectors_lower=smallest_other, num_ternary_differences=3**12-1, exact_zero_differences=zeros,
                min_word_distance=0. if zeros else best, min_distinct_state_distance=best,
                half_difference_witness=witness)


def rotate_half(h: np.ndarray, signs: np.ndarray, t: int, mode: str) -> np.ndarray:
    """One [B,6] step. Keep the half precision state between writes in every mode."""
    if mode not in MODES:
        raise ValueError(mode)
    theta = angles(t)
    x, y = h[:, ::2], h[:, 1::2]
    dtype = np.float64 if mode == "state_only" else np.float16
    c, s = np.cos(theta).astype(dtype), np.sin(theta).astype(dtype)
    b = (signs[:, None] / np.sqrt(3.)).astype(dtype)
    if mode == "numpy_half_matmul":
        q = np.zeros((6, 6), np.float16)
        for j in range(3):
            q[2*j:2*j+2, 2*j:2*j+2] = [[c[j], -s[j]], [s[j], c[j]]]
        out = h @ q.T
        out[:, ::2] += b
        return out
    if mode != "half_each_op":
        x, y, c, s, b = (z.astype(np.float64) for z in (x, y, c, s, b))
    new_x, new_y = c*x-s*y, s*x+c*y
    if mode == "half_dot_then_add":
        new_x = new_x.astype(np.float16).astype(np.float64)
    out = np.empty_like(h)
    out[:, ::2], out[:, 1::2] = new_x+b, new_y
    return out


def audit_ring(t: int) -> dict:
    """All 4096 words, 12 prefix checks, direct library nearest-neighbor audit."""
    words = np.array(list(product((-1, 1), repeat=12)), dtype=np.int16)
    orders, degree = common_degree(t)
    matrix = write_matrix(t)
    keys = integer_keys(words, degree)
    _, reps, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    exact = words @ matrix.T
    tree = cKDTree(exact[reps])
    sep = separation(t, degree)
    d = tree.query(exact[reps], k=2)[0][:, 1].min()
    assert abs(d - sep["min_distinct_state_distance"]) < 1e-12
    out = {}
    for mode in MODES:
        h = np.zeros_like(exact, dtype=np.float16)
        norms = []
        for j in range(12):
            h = rotate_half(h, words[:, j], t, mode)
            assert h.dtype == np.float16
            reference = words[:, :j+1] @ write_matrix(t, j+1).T
            err = h.astype(np.float64) - reference
            norms.append(float(np.linalg.norm(err, axis=1).max()))
        reduced = np.unique(h, axis=0).astype(np.float64)
        nearest = tree.query(h.astype(np.float64))[1]
        out[mode] = dict(max_final_l2=norms[-1], max_all_prefix_l2=max(norms),
                         max_final_coordinate=float(np.abs(err).max()),
                         worst_word=words[np.linalg.norm(err, axis=1).argmax()].tolist(),
                         prefix_max_l2=norms, distinct_half_states=len(reduced),
                         nearest_exact_state_errors=int((nearest != inverse).sum()),
                         min_distinct_half_distance=float(cKDTree(reduced).query(
                             reduced, k=2)[0][:, 1].min()))
    sv = np.linalg.svd(matrix, compute_uv=False)
    return dict(orders=orders, annihilator_degree=degree, states=len(reps),
                singular_values_6x12=sv.tolist(),
                singular_values_6x6=np.linalg.svd(write_matrix(t, 6), compute_uv=False).tolist(),
                nonzero_condition=float(sv.max()/sv.min()), distances=sep, fp16=out)


def step(a: int, t: int, op: int, x: int) -> tuple[int, int]:
    """Update finalized sum a and pending signed term t modulo five."""
    if op == 2:
        return a, t*x % 5
    return (a+t) % 5, (x if op == 0 else -x) % 5


def dynamic_counts(first: int, max_ops: int = 6):
    """Yield exact Bayes cells per first digit. Base-8 digits store symbolic counts."""
    assert 1 <= max_ops <= 6
    start = {(0, 0, first): 1}
    for m in range(1, max_ops+1):
        finish = defaultdict(lambda: [0]*5)
        live = defaultdict(int)
        for (hist, a, t), ways in start.items():
            for op in range(3):
                h = hist + (1 << (3*(5+op)))
                for digit in range(5):
                    a2, t2 = step(a, t, op, digit)
                    # First and last digits are explicit, so store internal counts only.
                    finish[h, digit][(a2+t2) % 5] += ways
                    if m < max_ops:
                        live[h + (1 << (3*digit)), a2, t2] += ways
        yield m, finish
        start = live


def direct_counts(first: int, m: int) -> dict:
    """Independent short-word enumeration using product segments and signed addition."""
    groups = defaultdict(lambda: [0]*5)
    for rest in product(range(5), repeat=m):
        for operators in product(range(3), repeat=m):
            terms = [first]
            for op, x in zip(operators, rest):
                if op == 2:
                    terms[-1] *= x
                else:
                    terms.append(x if op == 0 else -x)
            counts = [rest[:-1].count(k) for k in range(5)] + [operators.count(k) for k in range(3)]
            hist = sum(c * 8**k for k, c in enumerate(counts))
            groups[hist, rest[-1]][sum(terms) % 5] += 1
    return groups


def audit_arithmetic() -> list[dict]:
    """Uniform, noise-free, raw arithmetic. Each complete alternating expression is equally likely."""
    rows = [dict(length=2*m+1, total=0, cells=0, correct=0, ambiguous=0, direct_match=True if m <= 4 else None)
            for m in range(1, 7)]
    for first in range(5):
        for m, groups in dynamic_counts(first):
            if m <= 4:
                assert groups == direct_counts(first, m)
            row = rows[m-1]
            row["total"] += sum(map(sum, groups.values()))
            row["cells"] += len(groups)
            row["correct"] += sum(map(max, groups.values()))
            row["ambiguous"] += sum(max(v) < sum(v) for v in groups.values())
    for m, row in enumerate(rows, 1):
        assert row["total"] == 5 * 15**m
        assert row["cells"] == 25 * math.comb(m+3, 4) * math.comb(m+2, 2)
        acc = Fraction(row["correct"], row["total"])
        row.update(exact=str(acc), accuracy=float(acc))
        if m >= 2:
            assert acc <= Fraction(41, 45)
    return rows


def audit() -> dict:
    """No fitted model. Raw-symbol Bayes computations and binary-code diagnostics."""
    p = Fraction(10, 3**5) * Fraction(math.factorial(5), 5**5) * Fraction(2, 3)
    return dict(numpy=np.__version__, rings={k: audit_ring(t) for k, t in OFFSETS.items()},
                ma_scope="Raw digit and operator histograms, ordered endpoint digits",
                ma=audit_arithmetic(), ma_reset_probability=str(p))


if __name__ == "__main__":
    result = audit()
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    for name, r in result["rings"].items():
        print(name, r["singular_values_6x12"], r["distances"])
        for kind, log in r["fp16"].items():
            print(kind, log["max_final_l2"], log["max_all_prefix_l2"],
                  log["distinct_half_states"], log["nearest_exact_state_errors"])
    print(result["ma_reset_probability"], result["ma"])
