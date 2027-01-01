"""E9 receipt regrade using the single compressed archive, NumPy and no learner."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from itertools import product
from math import isclose, isfinite
from pathlib import Path
import random

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = tuple(range(9101, 9133))
MATCHED = ("fixed", "identity", "moment", "shuffle")
MODES = MATCHED + ("active", "active_plain", "watch")
BANDS = ("1-8", "9-16", "17-24", "25-32")
UNIT = np.eye(16)


def check(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def integers(x: list, shape: tuple[int, ...], low: int, high: int) -> np.ndarray:
    a = np.asarray(x)
    check(a.shape == shape and a.dtype.kind in "iu" and np.all((a >= low) & (a <= high)),
          f"Expected integers of shape {shape} in [{low}, {high}]")
    return a.astype(np.int64, copy=False)


def signed(x: list, shape: tuple[int, ...]) -> np.ndarray:
    a = integers(x, shape, -1, 1)
    check(np.all(a != 0), "Expected signed values")
    return a


def unpack(text: str) -> np.ndarray:
    """Recover 128 signed decisions, with the first row in the high bit."""
    check(isinstance(text, str) and len(text) == 32, "Expected a 128-action panel")
    bits = bytes.fromhex(text)
    check(len(bits) == 16, "Malformed panel")
    return np.array([1 if byte & (128 >> j) else -1 for byte in bits for j in range(8)])


def check_rules(record: dict) -> tuple[np.ndarray, int]:
    """Check task labels and both perfect matchings without regenerating any seeds."""
    tasks = signed(record["tables"], (32, 16))
    check(np.all(tasks.sum(1) == 0), "Unbalanced task")
    check(len({tuple(y*y[0]) for y in tasks}) == 32, "Duplicate rule up to sign")
    names = integers(record["names"], (32,), 0, 31)
    check(len(set(names)) == 32, "Repeated name")
    edges = []
    for key, tables in (("pairs", tasks[:24]), ("shifted", tasks[24:])):
        pairs = integers(record[key], (8, 2), 0, 15)
        check(len(set(pairs.ravel())) == 16, "Incomplete matching")
        for a, b in pairs:
            check(int(a ^ b).bit_count() > 1, "Forbidden one-bit edge")
            check(np.array_equal(tables[:, a], tables[:, b]), "Inconsistent matched cells")
        edges.append({tuple(sorted(p)) for p in pairs})
    overlap = len(edges[0] & edges[1])
    check(overlap < 8, "No change of matching")
    return tasks, overlap


def prefix_ids(rows: np.ndarray, used: set) -> np.ndarray:
    """Verify four physical layouts, all orders and all signs in a 16-row window."""
    groups = defaultdict(set)
    ids = []
    for a, b, c, d in rows.tolist():
        layout = tuple(sorted((a, b, c, d)))
        check(len(set(layout)) == 4 and not {4, 95}.intersection(layout), "Invalid layout")
        for p, q in ((a, c), (b, d)):
            check((p // 10 < 5) != (q // 10 < 5) and (p % 10 < 5) != (q % 10 < 5),
                  "First and second stone must be diagonally opposed")
        groups[layout].add((a, b, c, d))
        ids.append(8*int(a // 10 >= 5) + 4*int(b // 10 >= 5)
                   + 2*int(a % 10 >= 5) + int(b % 10 >= 5))
    check(len(groups) == 4 and sorted(ids) == list(range(16)), "Incomplete history window")
    for layout, orders in groups.items():
        check(layout not in used, "Repeated layout across panels or teaching windows")
        a, b, c, d = next(iter(orders))
        check(orders == {(a, b, c, d), (c, b, a, d), (a, d, c, b), (c, d, a, b)},
              "Incomplete within-layout intervention")
    used.update(groups)
    return np.asarray(ids)


def course(record: dict) -> dict:
    """Recompute true teaching and exam cells from logged four-stone histories."""
    used = set()
    tables, shared = check_rules(record)
    data = dict(tables=tables, shared=shared)
    for key in ("process", "final"):
        rows = integers(record[key+"_prefixes"], (128, 4), 0, 99)
        panel = np.concatenate([prefix_ids(x, used) for x in rows.reshape(8, 16, 4)])
        check(np.array_equal(integers(record[key], (128,), 0, 15), panel),
              "Exam cells disagree with prefixes")
        data[key] = panel
        data[key+"_pred"] = integers(record[key+"_pred"], (128,), 0, 15)
    rows = integers(record["prefixes"], (32, 6, 16, 4), 0, 99)
    data["cells"] = np.array([[prefix_ids(x, used) for x in lesson] for lesson in rows])
    data["layouts"] = len(used)
    check(len(used) == 832, "Teaching and exam layout count")
    data["bias"] = np.asarray(record["bias"], dtype=float)
    check(data["bias"].shape == (32, 3) and np.isfinite(data["bias"]).all(), "Missing native biases")
    return data


def check_source(record: dict) -> None:
    """Advance the physical layout RNG past all 128 E8 windows, without an E8 log."""
    source = record["source"]
    check(source == record["seed"] - 1000, "Source student does not match seed")
    rng = random.Random(source)
    pools = {(up, right): [p for p in range(100) if p not in (4, 95)
                            and (p >= 50, p % 10 >= 5) == (up, right)]
             for up, right in product((False, True), repeat=2)}
    used = set()
    first = [record[k+"_prefixes"][j:j+16] for k in ("process", "final") for j in range(0, 128, 16)]
    current = first + [x for lesson in record["prefixes"] for x in lesson]
    for expected in [None]*128 + current:
        histories = []
        for ab in product((False, True), repeat=2):
            while True:
                a, c, b, d = [rng.choice(pools[up, right if up else not right])
                              for right in ab for up in (True, False)]
                key = tuple(sorted((a, b, c, d)))
                if len(set(key)) == 4 and key not in used:
                    used.add(key)
                    break
            histories.extend([[a, b, c, d], [a, d, c, b], [c, b, a, d], [c, d, a, b]])
        rng.shuffle(histories)
        if expected is not None:
            check(histories == expected, "Layout stream differs from the E8 continuation")


def prior(evidence: np.ndarray, mode: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Derive the prior and conflict graph from previous purchased vote majorities."""
    observed = np.abs(evidence)
    overlap = observed.T @ observed
    gram = evidence.T @ evidence
    agree, disagree = (overlap + gram)//2, (overlap - gram)//2
    support = 1.9**agree * .1**disagree
    edges = np.where(support >= 15, (support / (15 + support))**2, 0.)
    np.fill_diagonal(edges, 0.)
    if mode in ("identity", "active_plain"):
        return UNIT, edges
    if mode == "moment":
        k = UNIT + gram
    else:
        k = UNIT + 9*edges
        np.fill_diagonal(k, 1 + 9*edges.sum(0))
        if mode == "shuffle":
            order = np.random.default_rng([seed, 905]).permutation(16)
            k = k[order][:, order]
    scale = np.sqrt(np.diag(k))
    return k / scale[:, None] / scale[None, :], edges


def request(order: np.ndarray, ids: np.ndarray, counts: np.ndarray,
            precision: np.ndarray, matched: bool, index: int) -> np.ndarray:
    """Recompute each requested row from the conditional variances before feedback."""
    if index >= 4:
        return order < 8
    counts = counts.copy()
    selected = np.zeros(16, dtype=bool)
    for _ in range(4):
        left = order[~selected[order]]
        if matched:
            row = left[np.argmin(counts[ids[left]])]
        else:
            # Independent precision-form recomputation, including within-window queries.
            variance = np.linalg.inv(precision + np.diag(20*counts)).diagonal()[ids[left]]
            if variance.max() < .35:
                break
            row = left[np.argmax(variance >= variance.max() - 1e-12)]
        selected[row] = True
        counts[ids[row]] += 1
    return selected


def predict(residual: np.ndarray, bias: float) -> np.ndarray:
    return np.where(residual + bias >= 0, 1, -1)


def regrade(record: dict, data: dict, mode: str, index: int, lesson: dict,
            evidence: list, totals: Counter) -> dict:
    """Regrade one lesson from pre-update actions through the independent endpoint."""
    seed = record["seed"]
    table = data["tables"][index]
    trace, curve, end = lesson["trace"], lesson["curve"], lesson["end"]
    check(len(trace) == len(curve) == 6 and len(end) == 3, "Missing windows or panels")
    t_bias, p_bias, _ = data["bias"][index]
    old = np.asarray(evidence, dtype=int).reshape(-1, 16)
    metric, graph = prior(old, mode, seed)
    check(lesson["strong"] == int((graph >= .8).sum()//2), "Strong edge count")
    precision = np.linalg.inv(metric)
    rng = np.random.default_rng([seed, index, 919])
    counts = np.zeros(16, dtype=int)
    votes = np.zeros(16, dtype=int)
    value = np.zeros(16)
    residual = np.zeros(16, dtype=int)
    reset = False
    fees, scores = [], []
    main = follow = joint = 0
    metrics = {}
    for i, (line, packed) in enumerate(zip(trace, curve)):
        ids = integers(line["pred"], (16,), 0, 15)
        a = signed(line["a"], (16,))
        b = signed(line["b"], (16,))
        branch = integers(line["branch"], (16,), 0, 1)
        y = integers(line["y"], (16,), -1, 1)
        truth = data["cells"][index, i]
        check(np.array_equal(branch, a < 0), "White branch and played action disagree")
        check(line["axis"] == (index + i + seed) % 2 and line["done"] == 16,
              "Invalid follow-up axis or incomplete episodes")
        answer = table[truth]
        other = 2*((truth >> (3 - 2*line["axis"] - branch)) & 1) - 1
        main += int(np.count_nonzero(a == answer))
        follow += int(np.count_nonzero(b == other))
        joint += int(np.count_nonzero((a == answer) & (b == other)))
        check(np.array_equal(a, predict(residual[ids], p_bias if i == 5 else t_bias)),
              "Pre-feedback action mismatch")
        actions = unpack(packed)
        check(np.array_equal(actions, predict(residual[data["process_pred"]], t_bias)),
              "Pre-update process actions disagree")
        correct = actions == table[data["process"]]
        fees.append(int(counts.sum()))
        scores.append(float(correct.mean()))
        if mode in MATCHED and i == 2:
            unseen = counts[data["process_pred"]] == 0
            metrics["unbought_rows8"] = int(unseen.sum())
            metrics["unbought_correct8"] = int(np.count_nonzero(correct & unseen))
        mask = request(rng.permutation(16), ids, counts, precision, mode in MATCHED, i)
        check(np.array_equal(y, np.where(mask, answer, 0)), "Incorrect paid prefix or answer")
        hits = int(np.count_nonzero(a == y))
        check((line["n"], line["hits"]) == (int(mask.sum()), hits), "Fee or paid hits mismatch")
        if i == 5:
            fit = predict(residual, t_bias)
            check(np.array_equal(signed(lesson["fit"], (16,)), fit), "Fitted action table")
            errors = int((counts.sum() - votes @ fit)//2)
        np.add.at(counts, ids, mask.astype(int))
        np.add.at(votes, ids, y)
        conflicts = int(np.count_nonzero(np.triu((graph >= .8) & (np.outer(votes, votes) < 0), 1)))
        reset |= mode == "watch" and conflicts >= 2
        check(line["clashes"] == conflicts and line["reset"] is reset, "Reset or conflict mismatch")
        before = value
        if i < 5:
            if reset:
                precision = UNIT
            value = np.linalg.solve(.05*precision + np.diag(counts), votes)
        step = float(np.linalg.norm(value - before))
        check(isclose(step, line["step"], abs_tol=1e-9, rel_tol=1e-9), "Update size mismatch")
        candidate = integers(line["output"], (16,), -1, 1)
        expected = np.where(np.abs(value) >= .10, np.sign(value), 0)
        check(np.array_equal(expected, candidate), "Fitted residual mismatch")
        if i == 5:
            check(np.array_equal(candidate, residual), "Validation altered candidate")
        residual = candidate
        totals["windows"] += 1
        totals["two_decision_rows"] += 16
        totals["paid"] += int(mask.sum())
        totals["validation_paid"] += int(mask.sum()) if i == 5 else 0
    d = lesson["decision"]
    paid = int(counts.sum())
    check((d["paid"], d["hits"], d["errors"]) == (paid, hits, errors), "Decision accounting")
    check(d["reset"] is reset and np.array_equal(d["table"], residual)
          and np.array_equal(d["witness"], np.sign(votes)), "Evidence or residual receipt")
    if reset:
        evidence.clear()
    evidence.append(np.sign(votes))
    admitted = d["action"] == "add"
    eligible = hits >= 7 and 8*errors <= fees[-1]
    check(d["action"] in ("add", "freeze") and (not admitted or eligible),
          "Admission without 7/8 and teaching fit")
    check(isfinite(d["step"]) and d["step"] >= 0 and (d["step"] > 0) == admitted
          and 0 <= d["drift"] <= 1e-8, "Invalid publication step or drift")
    release = unpack(lesson["release"])
    terminal = [unpack(v) for v in end]
    if admitted:
        check(lesson["release"] == curve[-1], "Registered process prediction changed")
        for observed, bias in zip(terminal, (t_bias, p_bias)):
            check(np.array_equal(observed, predict(residual[data["final_pred"]], bias)),
                  "Registered terminal prediction changed")
    endpoint = table[data["final"]]
    t, p, h = (float(np.mean(x == endpoint)) for x in terminal)
    qualified = admitted and min(t, p) >= .9
    totals["lessons"] += 1
    totals["panels_regraded"] += len(curve) + len(end) + 1
    totals["qualified"] += int(qualified)
    totals["eligible_freezes"] += int(eligible and not admitted)
    totals["registered"] += int(admitted)
    totals["resets"] += int(reset)
    check(scores[0] == .5, "Unexpected initial process performance")
    if mode in MATCHED:
        check(fees == [0, 4, 8, 12, 16, 24], "Incorrect matched feedback budget")
        for n, score in zip(fees, scores):
            metrics[f"curve_{n}"] = score
    for n in (80, 90):
        first = next((f for f, acc in zip(fees, scores) if acc*100 >= n), None)
        metrics[f"hit{n}"] = int(first is not None)
        metrics[f"wait{n}"] = first if first is not None else 32
    metrics.update(paid=paid, end_T=t, end_P=p, end_H=h, eligible=int(eligible),
                   original=float(np.mean(unpack(record["original"][index]) == endpoint)),
                   added=int(admitted), qualified=int(qualified), reset=int(reset),
                   release_T=float(np.mean(release == table[data["process"]])),
                   main=main/96, follow=follow/96, both=joint/96)
    return metrics


def previous_questions(before: list, after: list, ids: np.ndarray) -> tuple[Counter, dict]:
    """Regrade unregistered E8 paraphrases from their ordered binary operations."""
    check(len(before) == len(after) > 0, "Missing old paraphrases")
    totals = Counter()
    rates = []
    for (task, form, x), (other, index, y) in zip(before, after):
        check(task == other and form == index and form in (2, 3, 4), "Different old question")
        a, b, code = task
        check(0 <= a < 4 and 0 <= b < 4 and a != b and code in (6, 8, 9, 14), "Old rule")
        left, right = (ids >> (3 - a)) & 1, (ids >> (3 - b)) & 1
        truth = 2*((code >> (2*left + right)) & 1) - 1
        old, new = unpack(x), unpack(y)
        totals["old_rewrite_rows"] += len(ids)
        totals["old_before_hits"] += int(np.count_nonzero(old == truth))
        totals["old_after_hits"] += int(np.count_nonzero(new == truth))
        totals["old_action_changes"] += int(np.count_nonzero(old != new))
        rates.append([.5*sum(np.mean(v[truth == label] == label) for label in (-1, 1))
                      for v in (old, new)])
    old, new = np.mean(rates, axis=0)
    return totals, dict(before=float(old), after=float(new), loss=float(old-new))


def audit_seed(record: dict, totals: dict[str, Counter], formal: bool = True) -> tuple[dict, dict]:
    """Check paired requests and cost ledgers. Return per-lesson regrades for one student."""
    data = course(record)
    if formal:
        check_source(record)
    arms = {x["mode"]: x for x in record["results"]}
    check(len(record["results"]) == len(MODES) and set(arms) == set(MODES), "Comparison arms")
    reference = arms["fixed"]["lessons"]
    check(len(reference) == 32, "Missing fixed lesson")
    metrics, rewrites = {}, {}
    before = record["before"]
    check(len(before["base"]) == 4 and len(before["registered"])*3 == len(before["novel"])*2,
          "E8 prompt counts")
    for mode in MODES:
        arm = arms[mode]
        check(len(arm["lessons"]) == 32, "Missing lesson")
        check(arm["protected"] == 4 + len(before["registered"]), "Old protection count")
        counts = Counter()
        evidence, rows = [], []
        for j, lesson in enumerate(arm["lessons"]):
            try:
                result = regrade(record, data, mode, j, lesson, evidence, counts)
                for line, base in zip(lesson["trace"], reference[j]["trace"], strict=True):
                    check(line["pred"] == base["pred"], "Different observations at commitment")
                    if mode in MATCHED:
                        check(line["y"] == base["y"], "Mismatched paid prefixes")
                rows.append(result)
            except ValueError as problem:
                raise ValueError(f"{mode}, lesson {j+1} — {problem}") from problem
        cost = arm["cost"]
        check(cost["programs"] == counts["registered"] and cost["paid"] == counts["paid"],
              "Published program or payment ledger differs")
        check(cost["weights"] == 16*513 and cost["weights_bytes"] == 8*16*513
              and cost["protected_bytes"] == 2*8*cost["programs"]*(513+16)
              and cost["evidence_bytes"] == 2*8*16*16, "Array size accounting")
        rewrite_counts, rewrites[mode] = previous_questions(
            before["novel"], arm["old_rewrites"], data["final"])
        counts.update(rewrite_counts)
        totals[mode].update(counts)
        metrics[mode] = rows
    meta = dict(seed=record["seed"], shared_pairs=data["shared"], layouts=data["layouts"],
                protected=len(before["registered"])+4, inherited_paid=record["base_paid"],
                rewrite_balanced=rewrites)
    return metrics, meta


def summarize(students: list[dict]) -> tuple[dict, dict]:
    """Average over each eight-lesson band, then bootstrap differences by student."""
    samples = len(students)
    resample = np.random.default_rng(9181).integers(samples, size=(10000, samples))
    means, effects = {}, {}
    for band, start in zip(BANDS, (0, 8, 16, 24)):
        values = {}
        means[band], effects[band] = {}, {}
        for mode in MODES:
            rows = [x[mode][start:start+8] for x in students]
            keys = rows[0][0].keys()
            v = {k: np.array([[r[k] for r in group] for group in rows]) for k in keys}
            if mode in MATCHED:
                correct, total = v.pop("unbought_correct8"), v.pop("unbought_rows8")
                check(np.all(total > 0), "Empty unbought panel")
                v["unbought8"] = correct / total
            values[mode] = {k: entries.mean(1) for k, entries in v.items()}
            means[band][mode] = {k: float(scores.mean()) for k, scores in values[mode].items()}
        for a, b, fields in (
                ("fixed", "identity", ("curve_8", "unbought8", "wait80", "wait90")),
                ("fixed", "moment", ("curve_8", "unbought8")),
                ("fixed", "shuffle", ("curve_8", "unbought8")),
                ("active", "active_plain", ("paid", "qualified", "end_T")),
                ("watch", "active_plain", ("paid", "qualified", "end_T")),
                ("watch", "active", ("paid", "qualified", "end_T"))):
            key = f"{a}_minus_{b}"
            effects[band][key] = {}
            for field in fields:
                delta = values[a][field] - values[b][field]
                limits = np.quantile(delta[resample].mean(1), (.025, .975))
                effects[band][key][field] = [float(delta.mean()), *limits.tolist()]
    return means, effects


def audit(payload: bytes) -> dict:
    """Validate formal seeds and regrade the archived actions without a model or runner."""
    records = json.loads(gzip.decompress(payload))
    check(len(records) == len(SEEDS) and sorted(obj["seed"] for obj in records) == list(SEEDS),
          "Unexpected formal seed schedule")
    totals = {mode: Counter() for mode in MODES}
    students, cohort = [], []
    for obj in sorted(records, key=lambda x: x["seed"]):
        try:
            rows, meta = audit_seed(obj, totals)
        except ValueError as problem:
            raise ValueError(f"Seed {obj['seed']} — {problem}") from problem
        students.append(rows)
        cohort.append(meta)
    means, effects = summarize(students)
    rewrite_means = {mode: {k: float(np.mean([x["rewrite_balanced"][mode][k] for x in cohort]))
                            for k in ("before", "after", "loss")} for mode in MODES}
    return dict(status="passed", sha256=hashlib.sha256(payload).hexdigest(),
                seeds=SEEDS, cohort=cohort, totals=sum(totals.values(), Counter()),
                modes=totals, bands=means, effects=effects,
                rewrite_balanced=rewrite_means,
                shared_layouts=sum(x["layouts"] for x in cohort),
                four_arm_matched_windows=len(SEEDS)*32*6,
                notes=[
                    "Each E9 seed has 768 teaching and 64 panel layouts. Physical layout identity "
                    "uses the sorted first four points, independent of their presentation order.",
                    "All 7 policies regraded from the same archived cells. The 4 matched policies "
                    "share every prediction index, purchase mask and paid answer.",
                    "Candidate fits use the precision-form normal equations and past majority votes. "
                    "The sixth window supplies 8 validation decisions and no within-lesson refit.",
                    "Band means include all lessons. Qualified means added and at least 90% on "
                    "both final T and final P. Unbought8 is the mean per-lesson accuracy on process "
                    "rows whose predicted cells received no labels in the first two windows.",
                    "Paid excludes inherited labels. Wait80 and wait90 use the first process hit "
                    "and charge 32 for misses. Hit80 and hit90 are the observed reach fractions.",
                    "Old rewrite hit counts are raw. Rewrite_balanced averages binary balanced "
                    "accuracy by unregistered E8 expression and then by student.",
                    "Effects give mean, 2.5th and 97.5th percentiles of 10,000 paired whole-student "
                    "bootstrap samples, seed 9181."
                ], limitations=[
                    "The archive cannot independently establish causal ordering, actual Go suffix "
                    "legality, frozen-model features, query vectors, projection drift or the absence "
                    "of leakage. It supports consistency checks conditional on the logged data.",
                    "Unregistered and H predictions are rescored as reported. No nearest-neighbor "
                    "routing can be reconstructed without query features.",
                    "Previously protected E8 actions after training are not duplicated in the "
                    "archive. Old rewrite counts refer to unregistered E8 forms only.",
                    "E8 layout continuation uses its deterministic prefix schedule, without opening "
                    "an E8 artifact. The statistical unit is a student, not a board row."
                ])


def main() -> None:
    result = audit((RESULTS / "weave_main.json.gz").read_bytes())
    (RESULTS / "weave_audit.json").write_text(json.dumps(
        result, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n")
    print(result["status"], result["sha256"], result["totals"])
    for band, entry in result["effects"].items():
        print(band, "curve_8", entry["fixed_minus_identity"]["curve_8"],
              "active vs active_plain", entry["active_minus_active_plain"])


if __name__ == "__main__":
    main()
