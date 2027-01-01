"""E3. Causal PenDigits probes on a fixed orthogonal shift memory.

See analysis/readout_pen_plan.md. All generated panels stay outside the learner.
Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import time
from urllib.request import urlopen
import zipfile

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/pendigits/pendigits.zip"
PLAN = ROOT / "analysis/readout_pen_plan.md"
OUT = ROOT / "analysis/results/readout_pen"
URL = "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip"
DIGEST = {
    "zip": "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64",
    "tra": "e2b9eb9f0d0467e2b64a4816a3420edf2b8043447576f4b84337aba44a9f97d3",
    "tes": "8bd03229c5c5291fefe43e45465dd948d2645bf23328b9d993e0b777666b2015",
}
L = [0, 1, 5, 6]
ATTR = 2 * np.isin(np.arange(10), [1, 3, 5, 7, 9]).astype(int) - 1
RULES = np.array([ATTR, 2 * (np.arange(10) >= 5) - 1,
                  2 * np.isin(np.arange(10), [1, 2, 3, 6, 7]) - 1,
                  2 * np.isin(np.arange(10), [1, 4, 6, 8, 9]) - 1])
HIST = {"PQ": [0, 1], "PV": [0, 3], "UV": [2, 3]}
METHODS = ("separate", "scalar", "affine", "duplicate", "cumulative")
CHECKS = range(0, 65, 16)
ROT = np.array([[0.6, -0.8], [0.8, 0.6]])


def digest(a: np.ndarray) -> str:
    """Fingerprint a row manifest as little-endian int64."""
    return sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest()


def dataset(download: bool = False) -> tuple:
    """Split by original ID before constructing any stream, never by inferred writer."""
    if download and not ARCHIVE.exists():
        with urlopen(URL, timeout=60) as source:
            payload = source.read()
        if sha256(payload).hexdigest() != DIGEST["zip"]:
            raise ValueError("UCI archive SHA-256 changed")
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        ARCHIVE.write_bytes(payload)
    if sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST["zip"]:
        raise ValueError("Archive SHA-256 mismatch")
    parts = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for name, rows in (("tra", 7494), ("tes", 3498)):
            data = z.read("pendigits." + name)
            if sha256(data).hexdigest() != DIGEST[name]:
                raise ValueError(name)
            part = np.loadtxt(io.BytesIO(data), dtype=int, delimiter=",")
            assert part.shape == (rows, 17)
            parts.append(part)
    raw = np.vstack(parts)
    _, keep = np.unique(raw[:, :16], axis=0, return_index=True)
    rng = np.random.default_rng(420)
    train, test = (rng.permutation(np.sort(k)) for k in
                   (keep[keep < 7494], keep[keep >= 7494]))
    groups = (train[1000:], train[:1000], test[::2], test[1::2])
    meta = {"source": URL, "sha256": DIGEST, "duplicates_removed": len(raw) - len(keep),
            "splits": {k: {"n": len(g), "indices": digest(g),
                           "digits": np.bincount(raw[g, -1]).tolist()}
                       for k, g in zip(("train", "dev", "test", "endpoint"), groups)}}
    return raw[:, :16] / 100., raw[:, -1], groups, meta


@dataclass
class Batch:
    """Generator-side trajectory IDs [N,3], ordered queries [N,2], answers [N]."""
    ids: np.ndarray
    pos: np.ndarray
    y: np.ndarray

    def take(self, order: np.ndarray) -> "Batch":
        return Batch(self.ids[order], self.pos[order], self.y[order])

    def manifest(self) -> np.ndarray:
        return np.c_[self.ids, self.pos, self.y]


def old_queries(pool: np.ndarray, digits: np.ndarray, n: int,
                rng: np.random.Generator) -> Batch:
    """Use shared trajectory IDs for two independently paid single-position queries."""
    d = np.tile(np.r_[np.tile(np.arange(10), 6), L], (n // 64, 1))
    d = rng.permuted(d, axis=1).ravel()
    target = np.empty(n, int)
    for i in range(10):
        target[d == i] = rng.choice(pool[digits[pool] == i], (d == i).sum(), replace=False)
    ids = rng.choice(pool, (n, 3))
    pos = rng.integers(3, size=n)
    ids[np.arange(n), pos] = target
    return Batch(ids, np.c_[pos, (pos + 1) % 3], d)


def quartets(pool: np.ndarray, digits: np.ndarray, task: str, seed: int,
             rng: np.random.Generator, groups: int = 16, roles: bool = False,
             cross: bool = False) -> Batch:
    """Vary either queried attribute alone, holding context and other target fixed."""
    omitted = np.arange(3) == (seed % 3)
    k = rng.choice(np.flatnonzero(omitted == roles), groups)
    flip = rng.integers(2, size=groups)
    i, j = (k + 1 + flip) % 3, (k + 2 - flip) % 3
    side = rng.integers(2, size=groups).astype(bool)
    ids = np.zeros((groups, 4, 3), dtype=int)
    ids[np.arange(groups), :, k] = rng.choice(pool, (groups, 1))
    d = digits[pool]
    attrs = []
    for index, rule, arm, cells in ((i, 0, side, [0, 0, 1, 1]),
                                    (j, int(task == "D"), side ^ cross, [0, 1, 0, 1])):
        alt = np.zeros((groups, 2), dtype=int)
        for a in (False, True):
            for label in (-1, 1):
                pool_a = pool[(np.isin(d, L) == a) & (RULES[rule, d] == label)]
                alt[arm == a, int(label > 0)] = rng.choice(pool_a, (arm == a).sum())
        ids[np.arange(groups), :, index] = alt[:, cells]
        attrs.append(RULES[rule, digits[alt[:, cells]]])
    return Batch(ids.reshape(-1, 3), np.c_[i, j].repeat(4, axis=0),
                 (attrs[0] * attrs[1]).ravel())


def order64(split: bool, rng: np.random.Generator) -> np.ndarray:
    """Shuffle exactly the same 16 groups intact or by balanced Latin split."""
    q = rng.permutation(16)
    if split:
        rows = np.array([4 * q + (np.arange(16) + w) % 4 for w in range(4)])
    else:
        rows = (4 * q[:, None] + np.arange(4)).reshape(4, 16)
    return rng.permuted(rows, axis=1).ravel()


def kernel(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Gaussian Gram matrix on pairs of [n,16] and [m,16] trajectories."""
    return np.exp(2 * (x @ z.T) - (x*x).sum(1)[:, None] - (z*z).sum(1))


def warmup(x: np.ndarray, target: np.ndarray, y: np.ndarray) -> tuple:
    """Commit each 16-query prediction before expanding the Cholesky factor."""
    n = len(target)
    lower = np.zeros((n, n))
    pred, weight = np.empty(n), np.empty(0)
    for i in range(0, n, 16):
        j = i + 16
        z = x[target[i:j]]
        cross = kernel(z, x[target[:i]])
        pred[i:j] = cross @ weight
        block = solve_triangular(lower[:i, :i], cross.T, lower=True).T if i else cross
        lower[i:j, :i] = block
        lower[i:j, i:j] = np.linalg.cholesky(kernel(z, z) + .03*np.eye(16) - block @ block.T)
        factor = lower[:j, :j]
        rhs = solve_triangular(factor, y[:j], lower=True)
        weight = solve_triangular(factor.T, rhs)
    return weight, float(((pred >= 0) == (y > 0)).mean())


def code(x: np.ndarray, z: np.ndarray | None, weights: np.ndarray) -> np.ndarray:
    """Freeze real-valued trajectory embeddings. No group, rule or query enters."""
    return np.tanh((x - .5) @ weights) if z is None else np.tanh(3 * (kernel(x, z) @ weights))


def features(sequence: np.ndarray, pos: np.ndarray, method: str,
             private: bool = False) -> np.ndarray:
    """Shift three [n,2] writes, then address [n,2] late position pairs."""
    state = np.zeros_like(sequence)
    if method == "duplicate":
        copy = np.zeros_like(state)
    for item in sequence.transpose(1, 0, 2):
        state = np.roll(state, 1, axis=1)
        state[:, 0] += item
        if method == "duplicate":
            copy = np.roll(copy, 1, axis=1)
            copy[:, 0] += item @ ROT
    if method == "duplicate" and private:
        state = copy
    x, y = state[np.arange(len(pos))[:, None], 2 - pos].transpose(1, 0, 2)
    linear = np.c_[np.ones(len(pos)), x, y]
    if method == "affine":
        return linear
    return np.c_[linear, (x[:, :, None] * y[:, None, :]).reshape(-1, 4)]


def update(phi: np.ndarray, y: np.ndarray, w: np.ndarray, acc: tuple | None) -> np.ndarray:
    """Proximal window step or a cumulative ridge control, with no validation."""
    gram, rhs = phi.T @ phi, phi.T @ y
    if acc is not None:
        acc[0][:] += gram
        acc[1][:] += rhs
        gram, rhs = acc
    else:
        rhs += 5.6 * w
    return np.linalg.solve(gram + 5.6 * np.eye(len(w)), rhs)


def conduct(x: np.ndarray, z: np.ndarray | None, weights: np.ndarray, phases: list,
            method: str, keys: dict) -> tuple:
    """Use paid labels only after prediction. Returns checkpoints before any exam."""
    heads = 1 if method == "scalar" else 2
    width = 5 if method == "affine" else 9
    w = np.zeros((heads, width))
    stats = [(np.zeros((width, width)), np.zeros(width)) if method == "cumulative"
             else None for _ in range(heads)]
    trace, correct, steps, lat, upl = [w.copy()], [], [], [], []
    for task, batch in phases:
        head = keys[task] % heads
        for start in range(0, 64, 16):
            sl = slice(start, start + 16)
            t = time.perf_counter_ns()
            seq = code(x[batch.ids[sl].ravel()], z, weights).reshape(16, 3, 2)
            old = task in "AB"
            phi = features(seq, batch.pos[sl], method, head == 1 and not old)
            pred = (phi[:, 1 + keys[task]] if old else phi @ w[head]) >= 0
            lat.append((time.perf_counter_ns() - t) / 1000)
            y = batch.y[sl]
            correct.append(int((pred == (y > 0)).sum()))
            if not old:
                t = time.perf_counter_ns()
                new = update(phi, y, w[head], stats[head])
                upl.append((time.perf_counter_ns() - t) / 1000)
                steps.append(float(np.linalg.norm(new - w[head])))
                w[head] = new
            trace.append(w.copy())
    return np.stack(trace), dict(correct16=correct, step_l2=steps, infer_us16=lat,
                                 update_us16=upl, coefficients=w.size, state_bytes=96 if
                                 method == "duplicate" else 48, accum_bytes=sum(
                                 a.nbytes for pair in stats if pair for a in pair))


def metric(pred: np.ndarray, y: np.ndarray) -> tuple:
    """Balanced 2×2 interventions make sample accuracy equal balanced accuracy."""
    ok = (pred == (y > 0)).reshape(-1, 2, 2)
    return float(ok.mean()), float(ok.all(axis=1).mean()), float(ok.all(axis=2).mean())


def sample_stream(d: np.ndarray, train: np.ndarray,
                  seed: int, n: int) -> tuple:
    """Build manifests outside the model, including the two matched orderings."""
    rng, warm, ordering = (np.random.default_rng([seed, j]) for j in range(3))
    keys = dict(A=0, B=1, C=int(rng.integers(2)))
    keys["D"] = 1 - keys["C"]
    history = old_queries(train, d, n, warm)
    target = history.ids[np.arange(n), history.pos[:, 0]]
    remaining = np.setdiff1d(train, target)
    seq = "CDACBDBA" if seed % 2 == 0 else "DCBDACAB"
    streams = {"intact": [], "split": []}
    for task in seq:
        if task in "AB":
            batch = old_queries(remaining, d, 64, rng)
            for phases in streams.values():
                phases.append((task, batch))
        else:
            batch = quartets(remaining, d, task, seed, rng)
            for name, phases in streams.items():
                phases.append((task, batch.take(order64(name == "split", ordering))))
    ids = np.r_[history.ids.ravel(), history.ids.ravel(),
                np.concatenate([b.ids.ravel() for _, b in streams["intact"]])]
    _, count = np.unique(ids, return_counts=True)
    log = dict(seed=seed, sequence=seq, c_key=keys["C"], omitted=seed % 3,
               history=digest(history.manifest()), training_digit_counts=np.bincount(d[ids]).tolist(),
               training_trajectory_uses=np.bincount(count).tolist(),
               paid_queries=n*2 + 512, manifest={o: digest(np.vstack([b.manifest()
               for _, b in phases])) for o, phases in streams.items()})
    return history, target, keys, streams, log


def panels(d: np.ndarray, pool: np.ndarray, seed: int, final: bool = False) -> dict:
    """Independent, fixed assessment panels, with one irrelevant-position substitution."""
    rng = np.random.default_rng([seed, 11 if final else 10])
    exams = {}
    for task in "CD":
        for name, role, pair in (("main", False, False), ("roles", True, False),
                                 ("digits", False, True), ("both", True, True)):
            if final and name != "main":
                continue
            exams[task, name] = quartets(pool, d, task, seed, rng, 128, role, pair)
        b = exams[task, "main"]
        ids, k = b.ids.copy(), 3 - b.pos.sum(1)
        row = np.arange(len(k))
        new = rng.choice(pool, len(row))
        while (same := (d[new] == d[ids[row, k]])).any():
            new[same] = rng.choice(pool, same.sum())
        ids[row, k] = new
        exams[task, "intervention"] = Batch(ids, b.pos, b.y)
    return exams


def assess(trace: np.ndarray, sequence: str, method: str, keys: dict,
           encoded: np.ndarray, exams: dict, endpoint: dict, old: list) -> dict:
    """Offline evaluation after all 32 committed windows. The last axis is time."""
    result = {"old": old, "F_old": 0.0 if old else None}
    joint = min(old) >= .8 if old else None
    for task in "CD":
        head = keys[task] % trace.shape[1]

        def predict(b: Batch, all_times: bool = False) -> np.ndarray:
            phi = features(encoded[b.ids], b.pos, method, head == 1)
            coef = trace[:, head].T if all_times else trace[-1, head]
            return phi @ coef >= 0

        b = exams[task, "main"]
        answers = predict(b, True)
        curve = (answers == (b.y[:, None] > 0)).mean(0)
        first = 4 * sequence.index(task)
        scores = curve[first:first+5]
        hit = next((j for j in CHECKS if scores[j // 16] >= .8), None)
        ret = float(curve[4 * sequence.rindex(task)])
        new = dict(curve=curve.tolist(), N80=hit, return_score=ret,
                   score64=float(scores[-1]), final=float(curve[-1]),
                   interventions=metric(answers[:, -1], b.y),
                   invariant=float((predict(exams[task, "intervention"]) == answers[:, -1]).mean()))
        for name in ("roles", "digits", "both", "endpoint"):
            panel = endpoint[task, "main"] if name == "endpoint" else exams[task, name]
            new[name] = metric(predict(panel), panel.y)[0]
        result[task] = new
        if old:
            joint = bool(joint and hit is not None and min(ret, curve[-1]) >= .8)
    result["joint"] = joint
    return result


def run_seed(data: tuple, n: int, seed: int, dev: bool) -> dict:
    """Run one training cluster. No exam-dependent decisions occur within a stream."""
    x, d, (train, valid, test, endpoint), _ = data
    if dev:
        test = endpoint = valid
    h, target, keys, streams, log = sample_stream(d, train, seed, n)
    exams = panels(d, test, seed)
    last = panels(d, endpoint, seed, True)
    log["exam_manifest"] = digest(np.vstack([b.manifest() for b in
                                            list(exams.values()) + list(last.values())]))
    log["results"] = {}
    rng = np.random.default_rng([seed, 14])
    for history in (("PQ",) if dev else ("PQ", "PV", "UV", "reset", "fresh")):
        z = x[target] if history != "fresh" else None
        rules = HIST.get(history, [0, 1])
        warm_acc = []
        t = time.perf_counter()
        if history in HIST:
            learned = [warmup(x, target, RULES[r, h.y]) for r in rules]
            weights = np.stack([w for w, _ in learned], axis=1)
            warm_acc = [s for _, s in learned]
        elif history == "reset":
            weights = rng.normal(size=(n, 2)) / np.sqrt(n)
        else:
            weights = rng.normal(size=(16, 2))
        warm_s = time.perf_counter() - t
        runs = {}
        for name, phases in streams.items():
            if dev and name == "split":
                continue
            paid = [(task, Batch(b.ids, b.pos, RULES[rules[keys[task]], b.y])
                     if task in "AB" else b) for task, b in phases]
            for method in METHODS if history == "PQ" and not dev else ("separate",):
                runs[name + "/" + method] = conduct(x, z, weights, paid, method, keys)
        # The learner only sees stream data above. Evaluate checkpoint arrays offline.
        encoded = np.zeros((len(x), 2))
        pool = np.union1d(test, endpoint)
        for block in np.array_split(pool, 8):
            encoded[block] = code(x[block], z, weights)

        def old_score(pool: np.ndarray) -> list:
            scores = []
            for i, r in enumerate(rules):
                y = RULES[r, d[pool]] > 0
                pred = encoded[pool, i] >= 0
                scores.append(float(np.mean([pred[y].mean(), (~pred[~y]).mean()])))
            return scores if warm_acc else []

        old = old_score(test)
        details = dict(warmup_acc=warm_acc, warmup_s=warm_s, endpoint_old=old_score(endpoint),
                       frozen_bytes=weights.nbytes + (0 if z is None else z.nbytes),
                       labels=(2*n if warm_acc else 0) + 512, runs={})
        for name, (trace, cost) in runs.items():
            metrics = assess(trace, log["sequence"], name.split("/")[1], keys,
                             encoded, exams, last, old)
            details["runs"][name] = dict(**metrics, **cost)
        log["results"][history] = details
    return log


def summarize(runs: list) -> dict:
    """Keep all nonattainers, including in restricted waiting-time estimates."""
    out = {}
    for h, item in runs[0]["results"].items():
        for name in item["runs"]:
            logs = [r["results"][h]["runs"][name] for r in runs]
            old = np.array([l["old"] for l in logs])
            joint = sum(l["joint"] for l in logs) if old.size else None
            row = {"old": old.mean(0).tolist(), "joint": joint, "n": len(logs),
                   "cost": {k: np.percentile(np.concatenate([l[k] for l in logs]),
                                             [50, 95]).tolist()
                            for k in ("infer_us16", "update_us16", "step_l2")},
                   "online": sum(sum(l["correct16"]) for l in logs)/(len(logs)*512),
                   "old_pass": int((old.min(1) >= .8).sum()) if old.size else None}
            if joint is not None:
                row["joint_ci"] = list(binomtest(joint, len(logs)).proportion_ci(.95))
            for t in "CD":
                rs = [l[t] for l in logs]
                hit = np.array([r["N80"] if r["N80"] is not None else 80 for r in rs])
                row[t] = {k: float(np.mean([r[k] for r in rs])) for k in
                          ("score64", "return_score", "final", "roles", "digits", "both",
                           "endpoint", "invariant")}
                row[t]["pairs"] = np.mean([r["interventions"][1:] for r in rs], 0).tolist()
                row[t]["hits"] = [int((hit <= i).sum()) for i in CHECKS]
                row[t]["T64"] = float(np.minimum(hit, 64).mean())
                row[t]["end64_pass"] = sum(r["score64"] >= .8 for r in rs)
            out[h + "/" + name] = row
    return out


def contrasts(runs: list) -> dict:
    """Paired seed contrasts. Resample within the two order strata."""
    rng = np.random.default_rng(109)
    ix = np.hstack([rng.choice(np.arange(i, len(runs), 2),
                              (10000, len(runs)//2)) for i in range(2)])

    def metrics(h: str, name: str) -> np.ndarray:
        logs = [r["results"][h]["runs"][name] for r in runs]
        return np.array([[l[t]["N80"] if l[t]["N80"] is not None else 80
                          for t in "CD"] for l in logs])

    def estimate(delta: np.ndarray) -> dict:
        diff = delta.mean(1)
        bounds = np.percentile(diff[ix].mean(1), [2.5, 97.5]).tolist()
        return dict(mean=float(diff.mean()), ci=bounds,
                    degenerate=bounds[0] == bounds[1])

    out = {}
    a = metrics("PQ", "intact/separate")
    for h, name in [(h, "intact/separate") for h in ("UV", "PV", "fresh", "reset")] + [
            ("PQ", "split/separate"), ("PQ", "intact/scalar")]:
        b = metrics(h, name)
        valid = (a <= 64) & (b <= 64) & (b > 0)
        both = (a <= 64) & (b <= 64)
        out[h + "/" + name] = dict(
            delta_T64=estimate(np.minimum(b, 64) - np.minimum(a, 64)),
            delta_P64=estimate((a <= 64).astype(int) - (b <= 64).astype(int)),
            both=int(both.sum()), ref_only=int(((a <= 64) & (b > 64)).sum()),
            other_only=int(((b <= 64) & (a > 64)).sum()), neither=int(((a > 64) & (b > 64)).sum()),
            zero_denom=int((b == 0).sum()), valid_G=int(valid.sum()),
            G=float(((b[valid]-a[valid])/b[valid]).mean()) if valid.any() else None)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    data = dataset(args.download)
    src = sha256(Path(__file__).read_bytes()).hexdigest()
    common = dict(protocol=sha256(PLAN.read_bytes()).hexdigest(), source=src,
                  data=data[-1], numpy=np.__version__, python=platform.python_version())
    dev_path = OUT.with_name("readout_pen_dev.json")
    if args.dev:
        budgets = []
        for n in (64, 256, 1024):
            logs = [run_seed(data, n, seed, True) for seed in range(701, 709)]
            count = 0
            for l in logs:
                r = l["results"]["PQ"]["runs"]["intact/separate"]
                count += int(min(*r["old"], r["C"]["score64"], r["D"]["score64"]) >= .8)
            summary = summarize(logs)
            print(n, count, summary, flush=True)
            budgets.append(dict(n=n, n_pass=count, summary=summary, logs=logs))
            if count >= 7:
                break
        dev_path.write_text(json.dumps(dict(**common, n=n, budgets=budgets), allow_nan=False))
    else:
        dev = json.loads(dev_path.read_text())
        if dev["source"] != src or dev["protocol"] != common["protocol"]:
            raise ValueError("Development record mismatch")
        logs = []
        for seed in range(8100, 8132):
            logs.append(run_seed(data, dev["n"], seed, False))
            print(seed, flush=True)
        summary, diffs = summarize(logs), contrasts(logs)
        OUT.with_suffix(".json").write_text(json.dumps(
            dict(**common, n=dev["n"], summary=summary, contrasts=diffs, runs=logs),
            allow_nan=False))
        print(summary["PQ/intact/separate"], diffs)


if __name__ == "__main__":
    main()
