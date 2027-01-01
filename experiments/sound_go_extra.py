"""Exploratory repairs for E18. Uses the same games, no new confirmatory sample."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.sail_go import predict, step_after_label
from experiments.sound_go import (
    KEEP, OUTPUT, POLICIES, Commitment, Learner, Policy, Row, acquisition,
    contrast, lesson, load_inputs, project_threats,
)
from experiments.sound_go_data import SEED, Course, encode_course


RESULT = Path("analysis/results/sound_go_extra.json")
MODES = ("replay", "pilot", "erased_pilot", "verified", "fisher", "permuted")


def evidence(logits: np.ndarray, target: int) -> float:
    """Natural log probability ratio to a uniform choice, for a paid row."""
    centered = logits - logits.max()
    return float(centered[target] - np.log(np.exp(centered).mean()))


def historical_metric(history: np.ndarray) -> np.ndarray:
    """A damped inverse of paid old Fisher, independent of its overall scale."""
    scale = float(np.trace(history)) / len(history)
    identity = np.eye(len(history))
    if scale <= 1e-12:
        return identity
    return np.linalg.inv(identity + history / scale)


def rotate_step(step: np.ndarray, metric: np.ndarray) -> np.ndarray:
    """Change direction and preserve the Euclidean norm before protection."""
    move = metric @ step
    norm = float(np.linalg.norm(move))
    if norm <= 1e-14:
        return step
    return move * (np.linalg.norm(step) / norm)


class Variant(Learner):
    def __init__(self, mode: str, seed: int):
        if mode not in MODES:
            raise ValueError("unsupported diagnostic")
        policy = (POLICIES["active"] if mode == "pilot" else POLICIES["no_readout"]
                  if mode == "erased_pilot" else Policy("coupled"))
        super().__init__(policy)
        self.mode = mode
        self.check_pilot = mode in ("pilot", "erased_pilot")
        self.use_metric = mode in ("fisher", "permuted")
        self.order = np.random.default_rng(seed).permutation(len(self.weight))
        self.history = np.zeros((len(self.weight), len(self.weight))) if self.use_metric else None

    def begin(self) -> None:
        super().begin()
        self.probes = 0
        self.log_advantage = 0.
        self.cleared = False
        self.angles = []
        if self.check_pilot:
            self.frozen = self.weight.copy()
            self.local = np.eye(len(self.weight))
        if self.use_metric:
            old = self.history
            if self.mode == "permuted":
                old = old[np.ix_(self.order, self.order)]
            self.metric = historical_metric(old)

    def learn(self, offer: Commitment, target: int) -> tuple[float, int]:
        if not offer.buy:
            raise ValueError("unpaid move")
        if self.use_metric:
            self.paid += 1
            p = np.exp(offer.logits - offer.logits.max())
            p /= p.sum()
            centered = offer.x - p @ offer.x
            self.history += (centered.T * p) @ centered
            raw = step_after_label(offer.x, offer.logits, target, self.normals, None)
            delta = rotate_step(raw, self.metric)
            squared = float(raw @ raw)
            if squared > 1e-15:
                cosine = float(raw @ delta) / squared
                self.angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1., 1.)))))
            trial, rank = project_threats(self.weight, delta, self.anchors)
            distance = float(np.linalg.norm(trial - self.weight))
            self.weight = trial
            return distance, rank
        length, rank = super().learn(offer, target)
        if self.check_pilot and self.probes < KEEP:
            self.probes += 1
            self.log_advantage += evidence(predict(offer.x, self.frozen), target)
            self.local += offer.covariance
            if self.probes == KEEP and self.log_advantage < np.log(10.):
                self.precision = self.local.copy()
                self.cleared = True
        return length, rank

    def save(self, paid_rows: list[Row]) -> None:
        if self.mode == "verified":
            paid_rows = [(x, y) for x, y in paid_rows if int(predict(x, self.weight).argmax()) == y]
        super().save(paid_rows)


def run_variant(blocks: list, main: list, mode: str, seed: int) -> dict:
    learner = Variant(mode, seed)
    phases, audited, stats = [], [], []
    for phase, block in enumerate(blocks):
        mask = None if learner.check_pilot else main[phase]["mask"]
        point = lesson(learner, block, [b[1] for b in blocks[:phase]], mask)
        phases.append(point)
        if mode == "replay":
            for key in ["trajectory", "old_scores", "mask", "online", "length"]:
                np.testing.assert_allclose(point[key], main[phase][key], atol=1e-12, rtol=0)
        if phase < len(blocks) - 1:
            for x, target in block[0][:KEEP]:
                winner = int(predict(x, learner.weight).argmax())
                audited.append((x, winner, target))
        stats.append({
            "paid": point["paid"], "live": point["online"][0], "end": point["trajectory"][-1][1],
            "cleared": learner.cleared, "log_advantage": learner.log_advantage,
            "guard_bytes": sum(x.nbytes + 8 for x, _ in learner.anchors),
            "angle": float(np.mean(learner.angles)) if learner.angles else 0.,
        })
    decline = []
    for phase, current in enumerate(phases[:-1]):
        future = [point[phase] for p in phases[phase + 1:] for point in p["old_scores"]]
        decline.append(max(0., current["trajectory"][-1][1] - min(future)))
    changed = [(winner, y) for x, winner, y in audited if predict(x, learner.weight).argmax() != winner]
    return {
        "phases": stats, "old": float(np.mean(decline)), "flips": len(changed),
        "original_correct": sum(w == y for _, w, y in audited),
        "correct_flips": sum(w == y for w, y in changed),
        "anchors": len(learner.anchors), "paid": learner.paid,
        "fifth": stats[-1]["end"], "fifth_paid": stats[-1]["paid"],
        "later": float(np.mean([p["end"] for p in stats[1:]])),
        "online": float(np.mean([p["live"] for p in stats[1:]])),
        "resets": sum(p["cleared"] for p in stats[1:]),
        "angle": float(np.mean([p["angle"] for p in stats[1:]])),
        "guard_bytes": stats[-1]["guard_bytes"],
    }


def run_student(job: tuple[int, Course, dict]) -> dict:
    i, course, control = job
    blocks, _ = encode_course(course)
    trials = {name: run_variant(blocks, control["active"]["phases"], name, SEED + 200 + i)
              for name in MODES}
    for name in ("no_readout", "clock", "full"):
        baseline = control[name]
        rows = baseline["phases"]
        trials[name] = {
            "paid": sum(p["paid"] for p in rows), "fifth_paid": rows[-1]["paid"],
            "fifth": rows[-1]["trajectory"][-1][1],
            "later": float(np.mean([p["trajectory"][-1][1] for p in rows[1:]])),
            "online": float(np.mean([p["online"][0] for p in rows[1:]])),
            "old": float(np.mean(baseline["declines"])),
        }
    return trials


def main() -> None:
    original = json.loads(OUTPUT.read_text())
    courses, metadata = load_inputs()
    if original["input"] != metadata:
        raise AssertionError("unexpected E18 curriculum")
    jobs = [(i, c, original["streams"][i]["arms"]) for i, c in enumerate(courses)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(run_student, jobs))
    summary = {name: {k: float(np.mean([r[name][k] for r in records]))
                      for k in records[0][name] if k != "phases"} for name in records[0]}
    indices = np.random.default_rng(SEED + 2).integers(len(records), size=(10_000, len(records)))
    contrasts = {}
    for left, right in [
        ("pilot", "replay"), ("pilot", "clock"), ("pilot", "full"),
        ("erased_pilot", "no_readout"), ("verified", "replay"),
        ("fisher", "replay"), ("fisher", "permuted"),
    ]:
        contrasts[left + "_minus_" + right] = {
            k: contrast(np.array([r[left][k] - r[right][k] for r in records]), indices)
            for k in ("paid", "fifth_paid", "fifth", "later", "online", "old")}
    payload = {"scope": "post-hoc same E18 games", "summary": summary,
               "contrasts": contrasts, "streams": records}
    RESULT.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

