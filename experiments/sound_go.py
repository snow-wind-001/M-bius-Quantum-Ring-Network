"""E18. Causal acquisition on new JGDB games, with protected action rankings."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from experiments.sail_go import (
    STUDENTS, TEACH, WINDOW, basis, gap_vector, predict, score, step_after_label,
)
from experiments.sound_go_data import CACHE, Course, encode_course, sample


INPUT_DIGEST = "3c89e076f98c7b55e82d0b3ae7ce2814bbcfabfb2b8aacd29def710e409e1e45"
OUTPUT = Path("analysis/results/sound_go.json")
THRESHOLD = 0.0125
KEEP = 4
Row = tuple[np.ndarray, int]


@dataclass(frozen=True)
class Policy:
    acquire: str = "info"
    protect: str = "active"
    width: int = 48
    reset_readout: bool = False
    reset_precision: bool = False


POLICIES = {
    "active": Policy(),
    "coupled_plain": Policy("coupled", "none"),
    "coupled_old": Policy("coupled", "dyadic"),
    "coupled_last": Policy("coupled", width=20),
    "coupled_reset": Policy("coupled", "none", reset_readout=True),
    "last": Policy(width=20),
    "full": Policy("full"),
    "cold_full": Policy("full", "none", reset_readout=True),
    "clock": Policy("clock"),
    "no_precision": Policy(reset_precision=True),
    "no_readout": Policy("info", "none", reset_readout=True),
}


def acquisition(x: np.ndarray, logits: np.ndarray, precision: np.ndarray) -> tuple[float, np.ndarray]:
    """Per-dimension local Fisher trace, based on current logits only."""
    p = np.exp(logits - logits.max())
    p /= p.sum()
    centered = x - p @ x
    covariance = (centered.T * p) @ centered
    return float(np.trace(np.linalg.solve(precision, covariance)) / x.shape[1]), covariance


def threat(trial: np.ndarray, saved: list[Row]) -> np.ndarray | None:
    """Return the winner-minus-rival row for the largest observed violation."""
    normal, worst = None, -np.inf
    for x, winner in saved:
        logits = predict(x, trial)
        challenger = int(logits.argmax())
        if challenger != winner and logits[challenger] - logits[winner] > worst:
            worst = logits[challenger] - logits[winner]
            normal = x[winner] - x[challenger]
    return normal


def project_threats(weight: np.ndarray, delta: np.ndarray, saved: list[Row]) -> tuple[np.ndarray, int]:
    """Drop only threatened directions; refuse if exact winner replay fails.

    At each iteration rectification adds at most one independent normal in R^d.
    Already chosen differences have zero incremental change (up to rounding).
    """
    q = np.empty((len(weight), len(weight)))
    trial = weight + delta
    for rank in range(len(weight)):
        vector = threat(trial, saved)
        if vector is None:
            return trial, rank
        if rank:
            for _ in range(2):
                vector = vector - q[:rank].T @ (q[:rank] @ vector)
        size = float(np.linalg.norm(vector))
        if size <= 1e-10:
            return weight, rank + 1
        q[rank] = vector / size
        rows = q[:rank + 1]
        trial = weight + (delta - rows.T @ (rows @ delta))
    return weight, len(weight)


def backtrack(weight: np.ndarray, delta: np.ndarray, saved: list[Row]) -> tuple[np.ndarray, int]:
    """The E17 full-winner guard applied after the original pairwise projection."""
    for i in range(9):
        trial = weight + delta / (2**i)
        if threat(trial, saved) is None:
            return trial, i
    return weight, 9


@dataclass(frozen=True)
class Commitment:
    """All fields are decided before the current label is available."""
    x: np.ndarray
    logits: np.ndarray
    buy: bool
    information: float
    covariance: np.ndarray | None


@dataclass
class Learner:
    policy: Policy
    weight: np.ndarray = field(init=False)
    precision: np.ndarray | None = field(init=False)
    anchors: list[Row] = field(default_factory=list)
    paired: list[np.ndarray] = field(default_factory=list)
    normals: np.ndarray = field(init=False)
    paid: int = 0

    def __post_init__(self) -> None:
        self.weight = np.zeros(self.policy.width)
        self.precision = np.eye(self.policy.width) if self.policy.acquire == "info" else None
        self.normals = np.empty((0, self.policy.width))

    def begin(self) -> None:
        if self.policy.reset_readout:
            self.weight.fill(0.)
        if self.policy.reset_precision:
            self.precision = np.eye(self.policy.width)

    def commit(self, features: np.ndarray, index: int, shared: bool | None = None) -> Commitment:
        """Submit a ranking and payment intent using the arrived board and old state."""
        x = features[:, :self.policy.width]
        logits = predict(x, self.weight)
        request = self.policy.acquire
        information, covariance = 0., None
        if request == "info":
            information, covariance = acquisition(x, logits, self.precision)
            buy = index < KEEP or information >= THRESHOLD
        elif request == "clock":
            buy = index < KEEP or self.paid < 80
        elif request == "coupled" and shared is not None:
            buy = shared
        elif request == "full":
            buy = True
        else:
            raise ValueError("missing causal acquisition rule")
        return Commitment(x, logits, buy, information, covariance)

    def learn(self, offer: Commitment, target: int) -> tuple[float, int]:
        """Learn only from a purchased coordinate. The paid Fisher update survives rejection."""
        if not offer.buy:
            raise ValueError("cannot update from an unpurchased action")
        self.paid += 1
        if self.precision is not None:
            self.precision += offer.covariance
        step = step_after_label(offer.x, offer.logits, target, self.normals, None)
        if self.policy.protect == "active":
            next_weight, depth = project_threats(self.weight, step, self.anchors)
        elif self.policy.protect == "dyadic":
            next_weight, depth = backtrack(self.weight, step, self.anchors)
        else:
            next_weight, depth = self.weight + step, 0
        size = float(np.linalg.norm(next_weight - self.weight))
        self.weight = next_weight
        return size, depth

    def save(self, paid_rows: list[Row]) -> None:
        if self.policy.protect == "none":
            return
        for x, y in paid_rows:
            self.anchors.append((x, int(predict(x, self.weight).argmax())))
            if self.policy.protect == "dyadic":
                self.paired.append(gap_vector(x, self.weight, y))
        if self.paired:
            self.normals = basis(np.stack(self.paired))

    def payload(self) -> int:
        """Compact numerical state if saved rows are materialised in model width."""
        return (self.weight.nbytes + self.normals.nbytes
                + (0 if self.precision is None else self.precision.nbytes)
                + sum(x.nbytes + 8 for x, _ in self.anchors) + sum(x.nbytes for x in self.paired))


def evaluate(learner: Learner, rows: list[Row]) -> np.ndarray:
    return np.mean([score(predict(x[:, :learner.policy.width], learner.weight), target)
                    for x, target in rows], axis=0)


def lesson(learner: Learner, block: list, old: list, shared: list[bool] | None = None) -> dict:
    """Teach one phase. Only the evaluator inspects unpurchased outcomes.

    Coupled ablations receive the current pre-label bit of a replayed controller,
    never the next purchase or the total selected count.
    """
    learner.begin()
    train, test = block
    protected, purchased, trajectory, old_scores = [], [], [], []
    live, trace, lengths, masks, depths = [], [], [], [], []
    elapsed = 0.
    for i in range(len(train) + 1):
        if i % WINDOW == 0:
            trajectory.append([sum(masks), *evaluate(learner, test).tolist()])
            old_scores.append([float(evaluate(learner, rows)[0]) for rows in old])
        if i == len(train):
            break
        x, target = train[i]
        t0 = time.perf_counter()
        offer = learner.commit(x, i, None if shared is None else shared[i])
        masks.append(offer.buy)
        trace.append(offer.information)
        if offer.buy:
            length, depth = learner.learn(offer, target)
            lengths.append(length)
            depths.append(depth)
            if len(purchased) < KEEP:
                purchased.append((offer.x, target))
        elapsed += time.perf_counter() - t0
        # The evaluator can score offline after the irreversible prediction.
        live.append(score(offer.logits, target))
    if len(purchased) != KEEP:
        raise RuntimeError("incomplete anchor purchases")
    for x, target in purchased:
        winner = int(predict(x, learner.weight).argmax())
        protected.append((x, winner, target))
    learner.save(purchased)
    if threat(learner.weight, learner.anchors) is not None:
        raise AssertionError("deployed anchor winner drift")
    return {
        "mask": masks, "trajectory": trajectory, "old_scores": old_scores,
        "online": np.mean(live, axis=0).tolist(), "paid": sum(masks),
        "first_correct": sum(winner == y for _, winner, y in protected),
        "n80_capped": next((point[0] for point in trajectory if point[3] >= .8), TEACH + 1),
        "mean_information": float(np.mean(trace)), "retracted": sum(d > 0 for d in depths),
        "rejected": sum(s <= 1e-12 for s in lengths), "length": sum(lengths),
        "max_depth": max(depths), "payload": learner.payload(), "online_seconds": elapsed,
    }


def run_policy(blocks: list, spec: Policy, shared: list[list[bool]] | None = None,
               branch: bool = False) -> dict:
    """One student. Transfers use copies, never modifying the main history."""
    learner = Learner(spec)
    phases, snapshots, audit = [], [], []
    for j, block in enumerate(blocks):
        if branch and j < len(blocks) - 1:
            snapshots.append(lesson(copy.deepcopy(learner), blocks[-1], []))
        phase = lesson(learner, block, [b[1] for b in blocks[:j]],
                       None if shared is None else shared[j])
        phases.append(phase)
        if j < len(blocks) - 1:
            for x, _ in block[0][:KEEP]:
                features = x[:, :spec.width]
                audit.append((features, int(predict(features, learner.weight).argmax())))
    if branch:
        snapshots.append(phases[-1])
    declines = []
    for j, phase in enumerate(phases[:-1]):
        baseline = phase["trajectory"][-1][1]
        later = [point[j] for next_phase in phases[j + 1:] for point in next_phase["old_scores"]]
        declines.append(max(0., baseline - min(later)))
    flips = sum(int(predict(x, learner.weight).argmax() != winner) for x, winner in audit)
    return {"phases": phases, "declines": declines, "flips": flips, "fifth": snapshots,
            "correct_anchors": sum(p["first_correct"] for p in phases[:-1])}


def run_student(course: Course) -> dict:
    blocks, error = encode_course(course)
    results = {}
    for name, spec in POLICIES.items():
        shared = None
        if spec.acquire == "coupled":
            shared = [p["mask"] for p in results["active"]["phases"]]
        results[name] = run_policy(blocks, spec, shared, branch=(name == "active"))
    for name, result in results.items():
        if POLICIES[name].protect != "none" and result["flips"]:
            raise AssertionError("retained first choice changed")
        if POLICIES[name].acquire == "coupled":
            if [p["mask"] for p in result["phases"]] != [p["mask"] for p in results["active"]["phases"]]:
                raise AssertionError("unequal feedback in coupled replay")
    return {"arms": results, "queue_error": error,
            "legal": [float(np.mean([len(x) for split in phase for x, _ in split])) for phase in blocks]}



def contrast(difference: np.ndarray, indices: np.ndarray) -> list[float]:
    means = difference[indices].mean(axis=1)
    return [float(difference.mean()), *np.quantile(means, [.025, .975]).tolist()]


def summarize(records: list[dict]) -> dict:
    """Student-paired contrasts. Repeated questions never count as fresh students."""
    from experiments.sound_go_data import SEED
    indices = np.random.default_rng(SEED + 1).integers(len(records), size=(10_000, len(records)))
    stats, values, effects = {}, {}, {}
    for name in POLICIES:
        trials = [record["arms"][name] for record in records]
        rows = [r["phases"] for r in trials]
        end = np.array([[p["trajectory"][-1][1:] for p in row] for row in rows])
        zero = np.array([[p["trajectory"][0][1] for p in row] for row in rows])
        live = np.array([[p["online"][0] for p in row] for row in rows])
        paid = np.array([[p["paid"] for p in row] for row in rows])
        n80 = np.array([[p["n80_capped"] for p in row] for row in rows])
        signal = {
            "paid": paid.sum(1), "fifth_paid": paid[:, -1],
            "fifth_mrr": end[:, -1, 0], "fifth_online": live[:, -1],
            "fifth_zero": zero[:, -1], "fifth_top10": end[:, -1, 2],
            "fifth_nll": end[:, -1, 3], "later_mrr": end[:, 1:, 0].mean(1),
            "later_online": live[:, 1:].mean(1),
            "old_decline": np.array([r["declines"] for r in trials]).mean(1),
            "worst_old": np.array([max(r["declines"]) for r in trials]),
        }
        values[name] = signal
        stats[name] = {
            **{key: float(val.mean()) for key, val in signal.items()},
            "phase_paid": paid.mean(0).tolist(), "phase_end": end.mean(0).tolist(),
            "phase_online": live.mean(0).tolist(), "phase_zero": zero.mean(0).tolist(),
            "n80_reached": (n80 <= TEACH).sum(0).tolist(), "n80_capped": n80.mean(0).tolist(),
            "flips": sum(r["flips"] for r in trials),
            "anchor_correct": sum(r["correct_anchors"] for r in trials),
            "max_payload": max(p["payload"] for row in rows for p in row),
            "mean_payload": float(np.mean([row[-1]["payload"] for row in rows])),
            **{f"total_{key}": sum(p[key] for row in rows for p in row)
               for key in ("paid", "length", "retracted", "rejected", "online_seconds")},
        }
    for name in POLICIES:
        if name != "active":
            effects[name] = {k: contrast(v - values[name][k], indices)
                             for k, v in values["active"].items()}
    branches = [record["arms"]["active"]["fifth"] for record in records]
    signals = {
        "paid": np.array([[b["paid"] for b in student] for student in branches]),
        "end": np.array([[b["trajectory"][-1][1] for b in student] for student in branches]),
        "top10": np.array([[b["trajectory"][-1][3] for b in student] for student in branches]),
        "nll": np.array([[b["trajectory"][-1][4] for b in student] for student in branches]),
        "online": np.array([[b["online"][0] for b in student] for student in branches]),
        "initial": np.array([[b["trajectory"][0][1] for b in student] for student in branches]),
        "n80": np.array([[b["n80_capped"] for b in student] for student in branches]),
    }
    change = {key: contrast(val[:, -1] - val[:, 0], indices) for key, val in signals.items()}
    paired = {key: [contrast(step, indices) for step in np.diff(val, axis=1).T]
              for key, val in signals.items()}
    monotone = np.all(np.diff(signals["paid"].mean(0)) <= 0)
    cost_quality = (monotone and change["paid"][2] < 0 and change["end"][1] > -.01
                    and effects["cold_full"]["fifth_mrr"][1] > -.01)
    retention = (stats["active"]["flips"] == 0
                 and effects["coupled_plain"]["old_decline"][2] < 0)
    return {
        "arms": stats, "active_minus_control": effects,
        "same_fifth": {key: val.mean(0).tolist() for key, val in signals.items()},
        "same_fifth_n80_reached": (signals["n80"] <= TEACH).sum(0).tolist(),
        "same_fifth_monotone_people": int((np.diff(signals["paid"], axis=1) <= 0).all(1).sum()),
        "extra_fork_purchases": int(signals["paid"][:, :-1].sum()),
        "four_minus_zero": change, "incremental": paired,
        "criteria": {"monotone": bool(monotone), "cost_quality": bool(cost_quality),
                     "retention": bool(retention), "joint": bool(cost_quality and retention)},
    }


def load_inputs() -> tuple[list[Course], dict]:
    """A digest-checked disposable cache avoids scanning the whole archive twice."""
    if CACHE.exists():
        encoded = CACHE.read_bytes()
        if hashlib.sha256(encoded).hexdigest() != INPUT_DIGEST:
            raise ValueError("unexpected E18 cache, recreate via experiments.sound_go_data")
        return json.loads(encoded)
    courses, metadata = sample()
    payload = json.dumps([courses, metadata], separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != INPUT_DIGEST:
        raise ValueError("E18 curriculum differs from the fixed sample")
    return courses, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, choices=[1, 2])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    start = time.perf_counter()
    courses, metadata = load_inputs()
    if len(courses) != STUDENTS:
        raise AssertionError("incorrect stream count")
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for i, record in enumerate(workers.map(run_student, courses), 1):
            records.append(record)
            print(f"stream {i}/{STUDENTS}", flush=True)
    report = summarize(records)
    out = {"input": metadata, "input_digest": INPUT_DIGEST, "threshold": THRESHOLD,
           "workers": args.workers, "wall_seconds": time.perf_counter() - start,
           "fields": ["paid", "mrr", "top1", "top10", "nll"],
           "queue_max_error": max(r["queue_error"] for r in records),
           "summary": report, "streams": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print(report["same_fifth"], report["criteria"])


if __name__ == "__main__":
    main()
