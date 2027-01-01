"""E2a. CPU/float64 late recall with one binary label per sequence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/results/readout_capacity.json"
SEEDS = tuple(range(32001, 32033))
SCHEDULES = {
    "base": ("base", "base", "base"),
    "expanded": ("base", "sum", "dual"),
    "register": ("register",) * 3,
}
LENGTHS = (6, 7, 12)
BUDGET = 512
STEP = 16
TIE = 1e-9


def words(n: int) -> np.ndarray:
    """Return the uniform support (2**n, n), earliest bit first."""
    return 2.0 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) - 1.0


def ring(n: int, theta: float = 0.0, d: int = 6) -> np.ndarray:
    """Unroll h <- Qh + eb into d by n write columns, with unit retention."""
    if d < 2 or d % 2:
        raise ValueError("A ring is made of complete rotation pairs")
    angles = np.arange(1, d, 2) * np.pi / d + theta
    phases = angles[:, None] * np.arange(n - 1, -1, -1)
    return np.stack((np.cos(phases), np.sin(phases)), axis=1).reshape(d, n) / np.sqrt(d / 2)


def encoder(name: str, n: int) -> np.ndarray:
    """Fixed final-state map. No query enters this computation."""
    if name == "register":
        return np.eye(n)
    if name == "dual":
        return np.vstack([ring(n, t) for t in (-np.pi / 12, np.pi / 12)]) / np.sqrt(2)
    if name == "sum":
        return np.vstack([ring(n), np.ones(n)])
    if name in ("base", "offset"):
        return ring(n, np.pi / 8 if name == "offset" else 0.0)
    raise ValueError(name)


def lessons(seed: int, n: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Draw one word index and query per row, plus paired order permutations."""
    rng = np.random.default_rng([seed, n])
    indices = rng.integers(0, 2**n, size=BUDGET)
    query = rng.permutation(np.resize(rng.permutation(n), BUDGET))
    orders = {"mixed": np.arange(BUDGET)}
    if n == 12:
        orders["within"] = np.concatenate([rng.permutation(row) for row in
                                           orders["mixed"].reshape(-1, STEP)])
        orders["blocked"] = np.argsort(query, kind="stable")
    return indices, query, orders


class Bank:
    """A separate affine predictor for each position, trained by normal equations."""

    def __init__(self, matrix: np.ndarray) -> None:
        d, n = matrix.shape
        self.matrix = matrix
        self.beta = np.zeros((n, d + 1))
        self.gram = np.zeros((n, d + 1, d + 1))
        self.rhs = np.zeros_like(self.beta)

    def design(self, rows: np.ndarray) -> np.ndarray:
        """Return (samples, d+1) delayed states with an intercept."""
        return np.column_stack((rows @ self.matrix.T, np.ones(len(rows))))

    def feedback(self, x: np.ndarray, pos: np.ndarray, y: np.ndarray) -> tuple[int, float]:
        """Lock all answers first. The learner receives one scalar per row."""
        hits = int(np.sum((np.sum(x * self.beta[pos], axis=1) > TIE) == (y > 0)))
        for k in np.unique(pos):
            selected = pos == k
            design = x[selected]
            self.gram[k] += design.T @ design
            self.rhs[k] += design.T @ y[selected]
        prev = self.beta
        self.beta = (np.linalg.pinv(self.gram, rcond=1e-12) @ self.rhs[..., None])[..., 0]
        return hits, float(np.linalg.norm(self.beta - prev))

    def resources(self) -> dict:
        """Persistent arrays in bytes. Excludes transient simulator and solver space."""
        return {"map": self.matrix.nbytes, "heads": self.beta.nbytes,
                "statistics": self.gram.nbytes + self.rhs.nbytes,
                "one_state": self.matrix.shape[0] * 8}


def run_bank(bank: Bank, ids: np.ndarray, query: np.ndarray) -> tuple[dict, np.ndarray]:
    """Use a full-support exam isolated from updates. Return aligned online answers."""
    n = bank.matrix.shape[1]
    domain = words(n)
    x_eval = bank.design(domain)
    seen = np.zeros(len(domain), dtype=bool)
    history, answers = [], np.zeros(BUDGET, dtype=bool)
    for stop in range(0, BUDGET + 1, STEP):
        hits, step = 0, 0.0
        if stop:
            sl = slice(stop - STEP, stop)
            rows, q = ids[sl], query[sl]
            x = bank.design(domain[rows])
            answers[sl] = np.sum(x * bank.beta[q], axis=1) > TIE
            hits, step = bank.feedback(x, q, domain[rows, q])
            seen[rows] = True
        right = (x_eval @ bank.beta.T > TIE) == (domain > 0)
        whole = right.all(axis=1)
        bits = right.mean(axis=0)
        history.append(dict(t=stop, correct=hits, step=step, word=float(whole.mean()),
                            mean=float(bits.mean()), worst=float(bits.min()), first=float(bits[0]),
                            unseen=int((~seen).sum()), unseen_correct=int(whole[~seen].sum())))
    time = next((r["t"] for r in history if r["word"] >= 0.8), None)
    return {"trace": history, "n80": time, "online": sum(r["correct"] for r in history) / BUDGET}, answers


def run_seed(seed: int) -> dict:
    """Train fixed schedules, archive old banks, and check their return predictions."""
    results, frozen = {}, {}
    mismatch = {"within": 0, "isometry": 0, "endpoint": 0, "return6": 0, "return7": 0}
    for col, n in enumerate(LENGTHS):
        idx, q, orders = lessons(seed, n)
        names = list(dict.fromkeys(chain[col] for chain in SCHEDULES.values()))
        if n == 7:
            names.append("offset")
        reference = {}
        for name in names:
            for order, perm in orders.items():
                bank = Bank(encoder(name, n))
                run, ans = run_bank(bank, idx[perm], q[perm])
                results[f"{n}/{name}/{order}"] = run
                aligned = ans[np.argsort(perm)]
                end = bank.design(words(n)) @ bank.beta.T > TIE
                if order == "mixed":
                    reference[name] = aligned, end
                    if n < 12:
                        frozen[n, name] = bank, end.copy()
                else:
                    mismatch["endpoint"] += int((end != reference[name][1]).sum())
                    if order == "within":
                        mismatch["within"] += int((aligned != reference[name][0]).sum())
                if n in (6, 12) and name in ("base" if n == 6 else "dual", "register"):
                    if name == "register":
                        mismatch["isometry"] += int((aligned != reference[order][0]).sum())
                        mismatch["isometry"] += int((end != reference[order][1]).sum())
                    else:
                        reference[order] = aligned, end
    for (length, _), (bank, initial) in frozen.items():
        pred = bank.design(words(length)) @ bank.beta.T > TIE
        mismatch[f"return{length}"] += int((pred != initial).sum())
    return {"seed": seed, "runs": results, "mismatch": mismatch}


def summarize(records: list[dict]) -> dict:
    """All-seed estimates with administrative right censoring at each horizon."""
    result = {}
    for name in records[0]["runs"]:
        runs = [r["runs"][name] for r in records]
        table = {}
        for b in [64, 256, 512]:
            rows = [r["trace"][b // STEP] for r in runs]
            times = [r["n80"] for r in runs]
            summary = {k: float(np.mean([row[k] for row in rows]))
                       for k in ("word", "mean", "worst", "first")}
            unseen = sum(row["unseen"] for row in rows)
            summary.update(pass_count=sum(t is not None and t <= b for t in times),
                           restricted=float(np.mean([b if t is None else min(t, b) for t in times])),
                           unseen=unseen, unseen_correct=sum(row["unseen_correct"] for row in rows))
            table[str(b)] = summary
        result[name] = {"horizons": table, "online": float(np.mean([r["online"] for r in runs]))}
    return result


def contrasts(records: list[dict]) -> dict:
    """Blocked minus mixed, resampling whole paired streams."""
    indices = np.random.default_rng(32105).integers(len(records), size=(10000, len(records)))
    result = {}
    for outcome in ("n80", "online"):
        def values(order: str) -> np.ndarray:
            data = [r["runs"][f"12/dual/{order}"][outcome] for r in records]
            return np.array([BUDGET if x is None else x for x in data])
        diff = values("blocked") - values("mixed")
        result[outcome] = {"mean": float(diff.mean()),
                           "ci95": np.quantile(diff[indices].mean(axis=1), [.025, .975]).tolist()}
    return result


def main() -> None:
    """Write reproducible per-stream checkpoints and resource counts."""
    runs = [run_seed(s) for s in SEEDS]
    resources = {}
    for name in runs[0]["runs"]:
        n, kind, _ = name.split("/")
        resources[f"{n}/{kind}"] = Bank(encoder(kind, int(n))).resources()
    output = dict(version=1, numpy=np.__version__, schedules=SCHEDULES, resources=resources,
                  summary=summarize(runs), contrasts=contrasts(runs), seeds=runs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, allow_nan=False, separators=(",", ":")) + "\n")
    print(OUT, output["contrasts"])
    for k, r in output["summary"].items():
        print(k, [round(h["word"], 4) for h in r["horizons"].values()],
              r["horizons"]["512"]["restricted"], round(r["online"], 5))
    print("Disagreements", {key: sum(r["mismatch"][key] for r in runs) for key in runs[0]["mismatch"]})


if __name__ == "__main__":
    main()
