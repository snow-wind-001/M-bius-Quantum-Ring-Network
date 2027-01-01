"""Independent delayed-admission study on Go23 lessons. No exam access here."""

from __future__ import annotations

from copy import copy
from time import perf_counter

import torch

from mqr.studies.go22_control import Lesson, scores
from mqr.studies.go22_ring import Guard, Student, View, update

MODES = ("late", "early", "now", "frozen")
TIE_ORDER = ("reuse", "flip", "readout", "private")


class Bank(Student):
    """Independent scalar scores with a per-route map into the bank of rotation pairs."""

    def __init__(self) -> None:
        super().__init__("dynamic")
        self.polarity = [1] * 4
        self.angle_of = [0]

    def copy(self) -> Bank:
        clone = copy(self)
        clone.routes, clone.polarity = self.routes.copy(), self.polarity.copy()
        clone.angle_of = self.angle_of.copy()
        clone.weights, clone.bias, clone.theta = self.weights.clone(), self.bias.clone(), self.theta.clone()
        return clone

    def grow(self, key: int, *, private: bool = True) -> None:
        """Create a zero score with either the base rotation or two new angle parameters."""
        if self.issued >= 3 or self.routes[key] != 0:
            raise ValueError("Growth requires an unused route and a key on the base")
        self.angle_of.append(len(self.theta) if private else 0)
        self.routes[key] = self.issued
        self.weights = torch.cat([self.weights, torch.zeros_like(self.weights[:1])])
        if private:
            self.theta = torch.cat([self.theta, torch.zeros_like(self.theta[:1])])
        self.issued += 1

    def resident_bytes(self) -> int:
        return super().resident_bytes() + len(self.angle_of)

    def evaluate(self, view: View, *, jac: bool = False, cut: bool = False) -> tuple:
        """Expand tied angles for the legacy evaluator and sum the tied Jacobian columns."""
        if len(self.theta) == self.issued:
            return super().evaluate(view, jac=jac, cut=cut)
        expanded = copy(self)
        expanded.theta = self.theta[self.angle_of]
        logits, matrix, terms = Student.evaluate(expanded, view, jac=jac, cut=cut)
        if jac:
            start = 4 + self.weights.numel()
            angles = matrix[:, start:].reshape(len(view), self.issued, 2)
            tied = matrix.new_zeros((len(view), len(self.theta), 2))
            for i, j in enumerate(self.angle_of):
                tied[:, j] += angles[:, i]
            matrix = torch.cat((matrix[:, :start], tied.flatten(1)), dim=1)
        return logits, matrix, terms


def shadows(model: Bank, key: int) -> dict[str, Bank]:
    """Never place the live model in the optimization pool."""
    variants = {name: model.copy() for name in ("reuse", "flip")}
    variants["flip"].polarity[key] *= -1
    if model.issued < 3 and model.routes[key] == 0:
        for name in ("readout", "private"):
            branch = model.copy()
            branch.grow(key, private=name == "private")
            variants[name] = branch
    return variants


def compare(reference: list[dict], candidate: list[dict]) -> tuple[dict, float]:
    """Screen on four unseen panels. Use accuracy gains and old declines in [−1,1]."""
    checks = {
        "pair": all(min(p["both_0"], p["both_1"]) >= .8 for p in candidate[:2]),
        "hits": all(c["hits"] >= r["hits"] + 1 for c, r in zip(candidate[:2], reference[:2])),
        "loss": all(c["loss"] <= r["loss"] - .01 for c, r in zip(candidate[:2], reference[:2])),
        "old": all(c["accuracy"] >= max(.8, r["accuracy"] - .05)
                   for c, r in zip(candidate[2:], reference[2:])),
    }
    change = [c["accuracy"] - r["accuracy"] for c, r in zip(candidate, reference)]
    net = (change[0] + change[1] + min(0, change[2]) + min(0, change[3])) / 2
    return checks, net


def select(reports: dict) -> str:
    """Maximize monitor net gain, then minimize structural complexity. Freeze on failure."""
    eligible = [k for k in TIE_ORDER if k in reports and all(reports[k]["checks"].values())]
    if not eligible:
        return "frozen"
    return min(eligible, key=lambda k: (-reports[k]["net"], TIE_ORDER.index(k)))


def phase(model: Bank, windows: list[Lesson], panels: list[Lesson], guard: Guard,
          replay: list[Lesson], archive: dict[int, Lesson], mode: str) -> tuple[list[Bank], dict]:
    """Run four 16-answer windows. Return immutable deployed snapshots and one receipt.

    late evaluates at W4, early selects at W1 then keeps only that shadow until W4,
    now publishes at W1 and stops updating, frozen never requests monitoring.
    """
    if mode not in MODES or len(windows) != 4 or len(replay) != 4:
        raise ValueError("Expected one four-window phase and a supported policy")
    key = int(windows[0].view.keys[0])
    if any(len(w.view) != 16 or not (w.view.keys == key).all() for w in windows):
        raise ValueError("Teaching windows must share a single key")
    if mode != "frozen" and (len(panels) != 4 or any(len(p.view) != 16 or
            not (p.view.keys == k).all() for p, k in zip(panels, [key, key, 0, 1]))):
        raise ValueError("Expected two current and two old monitoring panels")
    started = perf_counter()
    check_at = {"late": 4, "early": 1, "now": 1, "frozen": 0}[mode]
    publish_at = 1 if mode == "now" else 4
    candidates = shadows(model, key) if check_at else {}
    peak = resident = model.resident_bytes() + sum(m.resident_bytes() for m in candidates.values())
    work = dict(live=0, shadow=0, monitor=0, protection=0)
    reports = {name: dict(checks={}, steps=[]) for name in candidates}
    saved = [v for past, v in archive.items() if past != key]

    def check_floor(branch: Bank) -> bool:
        work["protection"] += len(guard.view)
        return float(guard.slack(branch).min()) >= -1e-8

    def recalls(branch: Bank) -> bool:
        for item in saved:
            work["protection"] += len(item.view) * 2
            original = model.evaluate(item.view)[0] * item.labels
            updated = branch.evaluate(item.view)[0] * item.labels
            if ((original > 0) & (updated < .35 * original)).any():
                return False
        return True

    def monitor(branch: Bank) -> list[dict]:
        work["monitor"] += 64
        return [scores(branch.evaluate(p.view)[0], p.labels) for p in panels]

    for name, branch in list(candidates.items()):
        ok = check_floor(branch)
        reports[name]["checks"]["initial"] = ok
        if not ok:
            del candidates[name]
    chosen = selected = "frozen"
    states, predictions, hits, pred_time = [], [], 0, 0.
    live = model
    reference = []
    for t, (row, old) in enumerate(zip(windows, replay), start=1):
        begin = perf_counter()
        logits = live.evaluate(row.view)[0]
        pred_time += perf_counter() - begin
        work["live"] += 16
        predictions.append((logits > 0).int().tolist())
        # All branch predictions are computed before revealing the shared teacher labels.
        for branch in candidates.values():
            branch.evaluate(row.view)
            work["shadow"] += 16
        hits += int(((logits > 0) == (row.labels > 0)).sum())
        for name, branch in candidates.items():
            step = update(branch, row.view, row.labels, guard, (old.view, old.labels))
            reports[name]["steps"].append(step)
            work["shadow"] += step["terms"]
            peak = max(peak, resident + branch.resident_bytes() + step["normal_bytes"])
            if not check_floor(branch):
                raise RuntimeError("Accepted update crossed an anchor floor")
        if t == check_at:
            reference = monitor(model)
            for name, branch in candidates.items():
                comparison = monitor(branch)
                checks, net = compare(reference, comparison)
                record = reports[name]
                checks.update(recall=recalls(branch), numerical=any(
                    s["accepted"] and s["step"] > 1e-9 for s in record["steps"]))
                record["checks"].update(checks)
                record.update(scores=comparison, net=net)
            selected = select(reports)
            candidates = {} if selected == "frozen" else {selected: candidates[selected]}
            resident = model.resident_bytes() + sum(m.resident_bytes() for m in candidates.values())
        if t == publish_at and selected != "frozen":
            trial = candidates[selected]
            if check_floor(trial) and recalls(trial):
                trial.active = trial.routes[key]
                live = trial
                chosen = selected
            candidates = {}
        states.append(live)
    elapsed = perf_counter() - started
    receipt = dict(key=key, mode=mode, selected=selected, published=chosen,
                   reference=reference, branches=reports, predictions=predictions, hits=hits,
                   terms=work, peak=peak, prediction_ms=1000*pred_time,
                   adaptation_ms=1000*(elapsed-pred_time), monitors=64 if check_at else 0)
    return states, receipt
