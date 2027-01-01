"""Independent E10 event regrade. No E10 student, encoder, runner or summary calls."""
from __future__ import annotations

import base64
from collections import Counter
import hashlib
from itertools import combinations, product
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from experiments.orbit_arena import draw
from mqr.studies import orbit_language as language
from mqr.studies.bridge_student import compress
from mqr.studies.relay_student import Query
from mqr.studies.weave_checkpoint import load

DATA = ROOT / ".external"
OUT = ROOT / "analysis/results/orbit_audit.json"
MODES = ("locked", "fixed", "grow", "plain", "compact", "active")
SEEDS = tuple(range(9301, 9333))
TERMS = tuple((i,) for i in range(12)) + tuple(
    (4*a+i, 4*b+j) for a, b in combinations(range(3), 2) for i, j in product(range(4), repeat=2))
GROUPS = (range(4), range(4, 8), range(8, 12),
          range(12, 28), range(28, 44), range(44, 60))


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def signed(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1, -1)


def symbols(x: np.ndarray) -> str:
    return "".join("+" if v > 0 else "-" if v < 0 else "0" for v in x)


def read_inputs() -> tuple:
    files = ("factor_questions.npz", "compose_language.npz", "bridge_qwen.npz")
    version = hashlib.sha256(b"".join((DATA/name).read_bytes() for name in files)).hexdigest()
    with np.load(DATA/files[-1], allow_pickle=False) as raw:
        event = compress(raw["event"].reshape(200, -1).astype(float), 200, 32, .35).reshape(2, 100, 32)
    with np.load(DATA/files[1], allow_pickle=False) as forms:
        qs = [Query(x.astype(float), float(b)/2, float(a)*2)
              for x, b, a in zip(forms["cue"][0], forms["base"][0], forms["scale"][0])]
    return version, event, qs[:4], language.questions()


def schedule(seed: int) -> tuple[list, list]:
    """Recreate shuffled rule assignments, directions and the final null course."""
    rng = np.random.default_rng([seed, 10001])
    start = rng.integers(2, size=3).tolist()
    units = [[4*g+(start[g] ^ j)] for g, j in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (2, 1))]
    pairs = [(a, b, rng.permutation(4).tolist()) for a, b in combinations(range(3), 2)]
    for j in range(3):
        for a, b, order in pairs:
            left, right = divmod(order[j], 2)
            units.append([4*a+left, 4*b+right])
    rules = [[unit, int(rng.choice([-1, 1]))] for unit in units]
    return rules + [[[], 0]], rng.permutation(16).tolist()


def truth(rows: np.ndarray) -> np.ndarray:
    """Derive signed BU, BR, WU, WR from points, without the environment's labels."""
    points = rows[:, :12].reshape(-1, 3, 4)[:, :, :2]
    signs = np.stack((points//10 >= 5, points % 10 >= 5), axis=-1)
    return 2*signs.astype(int).reshape(-1, 12)-1


def teacher(code: list, values: np.ndarray, seed: int) -> np.ndarray:
    columns, orientation = code
    if columns:
        output = orientation*values[:, columns[0]]
        return output if len(columns) == 1 else output * values[:, columns[1]]
    rng = np.random.default_rng(seed)
    return np.hstack([rng.permutation([1]*8+[-1]*8) for _ in range(len(values)//16)])


def dictionary(bits: np.ndarray) -> np.ndarray:
    return np.column_stack([bits[:, term].prod(axis=1) for term in TERMS])


def answer(x: np.ndarray, code: int, bias: float) -> np.ndarray:
    if code == 0:
        return np.full(len(x), 1 if bias >= 0 else -1, dtype=int)
    return signed((1 if code > 0 else -1)*x[:, abs(code)-1]+bias)


def block_reuse(cases: list) -> dict:
    """Distinguish whole-layout disjointness from partial four-stone matches."""
    counters = {}
    for aligned in (True, False):
        for colored in (True, False):
            label = ("same_slot" if aligned else "any_slot") + ("_colored" if colored else "_points")
            keys = []
            for n, window in enumerate(cases):
                for slot, stones in enumerate(window.moves[0, :12].reshape(3, 4)):
                    points = tuple(sorted(stones[::2])+sorted(stones[1::2]) if colored else sorted(stones))
                    keys.append((n, (slot if aligned else None, points)))
            exams = {key for index, key in keys if 8 <= index < 40}
            others = {key for index, key in keys if not 8 <= index < 40}
            counters[label+"_repeats"] = len(keys)-len(exams | others)
            counters[label+"_end_overlap"] = len(exams & others)
    return counters


def observations(seed: int, event: np.ndarray, student, old: list, seen: set) -> dict:
    """Regenerate all 240 physical layouts. Reconstruct the old columns by direct differences."""
    def window(section: int, j: int, lag: int):
        sample = draw(seed*100000+section*1000+j, lag)
        key = tuple(sorted(sample.moves[0, :12]))
        check(key not in seen, "Layout repeated across panels, lessons or seeds")
        seen.add(key)
        check(np.array_equal(truth(sample.moves), sample.truth.reshape(16, 12)), "Wrong physical signs")
        return sample

    progress = [window(1, j, j*2) for j in range(8)]
    exam = [window(2, j, 12+2*(j % 10)) for j in range(32)]
    witness = [window(3, j, j*2) for j in range(8)]
    stream = [window(i+4, j, (j % 6)*2) for i in range(16) for j in range(12)]
    cases = progress + exam + witness + stream
    prefix = np.vstack([w.moves[:, :12] for w in cases])
    raw = truth(prefix)
    base = student.book.base
    columns = base.columns()[:, base.atoms]
    check(columns.shape == (1089, 4) and base.search.selected == 4, "Old readout dimensions")
    predictions, secondary = [], None
    for slot in range(3):
        a, b, c, d = prefix[:, 4*slot:4*slot+4].T
        black, white = event[0, c]-event[0, a], event[1, d]-event[1, b]
        if not slot:
            # Retain only the first block for all old follow-up questions.
            state = np.stack((black, white), axis=1)[48*16:]
            secondary = np.column_stack([signed(student.score(state, q)) for q in old])
        for side in (black, white):
            side /= np.maximum(np.sqrt(np.sum(side*side, axis=1))[:, None], 1e-12)
        pair = (black[:, :, None]*white[:, None, :]).reshape(len(prefix), -1)
        matrix = np.column_stack((np.ones(len(prefix)), black, white, pair))
        predictions.append(signed(matrix @ columns))
    bits = np.hstack(predictions)
    x = dictionary(bits)
    return dict(stream=stream, witness=witness, partial=block_reuse(cases),
                progress=x[:128], exam=x[128:640],
                progress_y=raw[:128], exam_y=raw[128:640], train_y=raw[768:].reshape(16, 12, 16, 12),
                x=x[768:].reshape(16, 12, 16, 60), follow=secondary.reshape(16, 12, 16, 4))


def compare(codes: list[int], acc: np.ndarray, train: int, hits: np.ndarray,
            stored: set, awake: set, decision: dict) -> int:
    """Compute admission from independent paired differences and the 7/8 fit gates."""
    check(np.array_equal(decision["monitor"], acc/4), "Monitor fractions disagree")
    needs = [{i//4 for i in TERMS[abs(code)-1]} for code in codes]
    local = [0] + [j+1 for j, need in enumerate(needs) if need <= stored]
    incumbent = max(local, key=lambda j: acc[:, j].sum())
    best, best_score = 0, 0.
    for j, (code, needed, item) in enumerate(zip(codes, needs, decision["candidates"], strict=True), 1):
        add, wake = sorted(needed-stored), sorted((needed & stored)-awake)
        ref = incumbent if add else 0
        diff = (acc[:, j]-acc[:, ref])/4
        se = float(np.sqrt(np.sum((diff-diff.mean())**2)/12))
        score = float(diff.mean() - se/2 - .03*len(add) - .01*len(wake))
        fit = int(hits[abs(code)-1] if code > 0 else train-hits[abs(code)-1])
        valid = int(acc[:, j].sum())
        eligible = fit*8 >= train*7 and valid >= 14 and score > 0
        check((item["code"], item["add"], item["wake"], item["reference"]) == (code, add, wake, ref),
              "Wrong add, wake or incumbent")
        check((item["train"], item["valid"]) == (fit, valid) and item["eligible"] is eligible,
              "Incorrect teaching or monitoring gate")
        check(isclose(item["error"], se, abs_tol=1e-12)
              and isclose(item["score"], score, abs_tol=1e-12), "Wrong uncertainty or net gain")
        if eligible and score > best_score:
            best, best_score = code, score
    return best


def verify_window(ep, row: dict, actions: np.ndarray, ids: np.ndarray, labels: np.ndarray,
                  follow: np.ndarray, actual: np.ndarray, axis: int) -> np.ndarray:
    """Recreate commitments, the white reply, the second move and purchased verdicts."""
    check(row["actions"] == actions.tolist() and row["rows"] == ids.tolist(),
          "Prepayment action or mask mismatch")
    board = ep.fork()
    board.play(actions)
    branch, added = board.reply()
    check(row["branch"] == branch.tolist() and row["axis"] == axis
          and np.array_equal(branch, actions < 0) and np.array_equal(added[:, 1] >= 50, branch),
          "Incorrect branch or follow-up")
    secondary = follow[np.arange(16), 2*axis+branch]
    check(row["second"] == symbols(secondary), "Wrong secondary prediction")
    board.finish(secondary)
    mask = np.zeros(16, dtype=bool)
    mask[ids] = True
    paid = board.feedback(labels, mask)
    check(board.complete == row["completed"] == 16 and row["n"] == board.paid == len(ids),
          "Payment or completion mismatch")
    first = actions == labels
    second = secondary == actual[np.arange(16), axis+2*branch]
    check(paid == row["correct"] == first[ids].tolist() and all(type(v) is bool for v in row["correct"])
          and row["hits"] == sum(paid), "Wrong paid action verdicts")
    check(row["correct_first"] == int(first.sum()) and row["correct_both"] == int((first & second).sum()),
          "Reported online accuracy")
    # Only paid action verdicts are used for fitting and candidate comparison.
    return np.where(np.asarray(paid, dtype=bool), actions[ids], -actions[ids])


def lesson(record: dict, data: dict, mode: str, slot: int, result: dict, query: list,
           stored: set, awake: set, usage: np.ndarray, counts: Counter, receipt: dict | None) -> int:
    """Replay prequential choices from paid rows before consulting final outcomes."""
    seed, rule = record["seed"], record["rules"][slot]
    rng_seed = seed*1000+500+slot
    rng = np.random.default_rng(rng_seed)
    check(result["previous"] == sorted(stored) and len(result["trace"]) == 12, "Missing window")
    if receipt is not None:
        check(receipt["seed"] == rng_seed and len(receipt["steps"]) == 12, "Receipt schedule")
        for i in range(2):
            raw, bias, scale = receipt["prompts"][i]
            check(np.array_equal(np.frombuffer(base64.b64decode(raw), "<f8"), query[i].cue)
                  and (bias, scale) == (query[i].bias, query[i].scale)
                  and receipt["words"][i] == language.bodies("TP"[i], record["names"][slot]),
                  "Checkpoint prompt mismatch")
    progress = teacher(rule, data["progress_y"], seed*1000+slot)
    bias = query[0].bias
    path = [(0, float(np.mean(answer(data["progress"], 0, bias) == progress)))]
    prior = np.array([sum(usage[i % 4] for i in term)/len(term) for term in TERMS])
    prior /= max(1., usage.sum())
    if mode == "plain":
        prior.fill(0.)
    check(np.allclose(result["prior"], prior, atol=1e-12, rtol=0), "Improper historical prior")
    groups = GROUPS[:1] if mode == "locked" else GROUPS
    hits = np.zeros(60, dtype=int)
    proposal = train = 0
    monitor, codes = [], []
    stop = False
    for j, row in enumerate(result["trace"]):
        check(row["before"] == proposal, "Proposal changed before feedback")
        x, true = data["x"][slot, j], data["train_y"][slot, j]
        monitor_window = j >= 8
        limit = 4 if monitor_window else 0 if stop else 2
        ids = np.flatnonzero(rng.permutation(16) < limit)
        a = answer(x, proposal, query[int(monitor_window)].bias)
        y = teacher(rule, true, seed*10000+100*slot+j)
        labels = verify_window(data["stream"][12*slot+j], row, a, ids, y,
                               data["follow"][slot, j], true, (seed+slot+j) % 2)
        if receipt is not None:
            step = receipt["steps"][j]
            check(step == dict(bits=x[ids, :12].reshape(-1, 3, 4).tolist(), paid=ids.tolist(),
                               correct=row["correct"], actions=a[ids].tolist()), "Saved paid evidence")
        if monitor_window:
            monitor.append([int(np.count_nonzero(answer(x[ids], code, query[1].bias) == labels))
                            for code in [0]+codes])
            counts["monitor_labels"] += len(ids)
        elif len(ids):
            hits += (x[ids] == labels[:, None]).sum(axis=0)
            train += len(ids)
            correlation = 2*hits-train
            weighted = np.abs(correlation)*(1+prior/(1+train/4))
            best = [max(group, key=lambda k: weighted[k]) for group in groups]
            codes = [(k+1)*(1 if correlation[k] >= 0 else -1) for k in best]
            proposal = codes[int(np.argmax(weighted[best]))]
            path.append((train, float(np.mean(answer(data["progress"], proposal, bias) == progress))))
            top, runner = sorted(abs(correlation))[-2:][::-1]
            stop = mode == "active" and train >= 8 and top-runner >= 4 and train-top <= 2
        else:
            counts["skipped_teaching_windows"] += 1
        check(row["after"] == proposal, "Candidate refit mismatch")
        counts["windows"] += 1
        counts["two_action_cases"] += 16
        counts["first_hits"] += row["correct_first"]
        counts["both_hits"] += row["correct_both"]
    check(path == [(item["n"], item["acc"]) for item in result["curve"]], "Process curve")
    decision = result["decision"]
    check(decision["paid"] == train+16 and decision["teaching"] == train, "Invalid teaching bill")
    code = compare(codes, np.array(monitor), train, hits, stored, awake, decision)
    check(decision["code"] == code, "Selection or protection decision differs")
    needed = {k//4 for k in TERMS[abs(code)-1]} if code else set()
    action = ("freeze" if not code else "expand" if needed-stored
              else "wake" if needed-awake else "reuse")
    check(decision["action"] == action, "Lifecycle classification")
    if code:
        stored.update(needed)
        awake.clear()
        awake.update(stored if mode == "fixed" else {0} | needed)
        for k in TERMS[abs(code)-1]:
            usage[k % 4] += 1
    check(decision["stored"] == sorted(stored) and decision["awake"] == sorted(awake)
          and decision["dormant"] == sorted(stored-awake), "Stored or awake slots differ")
    counts["paid"] += train+16
    counts["lessons"] += 1
    counts[action] += 1
    counts["teaching_labels"] += train
    counts["candidates_checked"] += len(codes)
    counts["early_stops"] += int(train < 16)
    return code


def grade_end(data: dict, record: dict, j: int, item: dict, queries: list, code: int,
              location: int, counts: Counter) -> None:
    """Recompute each endpoint from the selected signed term and its own frozen bias."""
    rule = record["rules"][j]
    y = teacher(rule, data["exam_y"], record["seed"]*1000+950)
    check(item["truth"] == symbols(y), "Endpoint labels disagree")
    residual = (data["exam"][:, abs(code)-1]*np.sign(code) if code
                else np.zeros(len(y), dtype=int))
    check(item["located"] == [location if code else None]*3, "Wrong T/P/H routing")
    values = []
    for i, q in enumerate(queries):
        action = signed(residual + q.bias)
        acc = float((action == y).mean())
        check(item["end"][i] == symbols(residual) and item["actions"][i] == symbols(action)
              and item["accuracy"][i] == acc, "Terminal action or score mismatch")
        values.append(acc)
    success = bool(code and min(values[:2]) >= .90)
    counts["registered"] += int(code != 0)
    counts["qualified"] += int(success)
    counts["bad_admissions"] += int(bool(code) and not success)
    counts["noise_admissions"] += int(j == 15 and bool(code))
    counts["qualified_extras"] += int(success and j not in (0, 2, 15))
    counts["published_held_pass"] += int(bool(code) and values[2] >= .90)
    counts["end_actions_checked"] += len(y)*3
    if j not in (0, 2, 15):
        counts["extra_lessons"] += 1
        if code and any(k//4 not in {c//4 for c in TERMS[abs(code)-1]} for k in rule[0]):
            counts["missed_required_slot"] += 1
        if code and min(values[:2]) < .9:
            counts["bad_extra_admissions"] += 1


def paired(record: dict) -> Counter:
    """Require identical random masks except empty teaching windows after an active stop."""
    arms = {a["mode"]: a for a in record["results"]}
    check(len(arms) == len(record["results"]) == 6 and set(arms) == set(MODES), "Arm set")
    check(all(len(a["lessons"]) == 16 for a in arms.values()), "Course length")
    counts = Counter()
    for i in range(16):
        rows = [arms[m]["lessons"][i] for m in MODES]
        for j in range(12):
            sets = [item["trace"][j]["rows"] for item in rows]
            check(all(p == sets[0] for p in sets[1:-1]), "Unequal fixed-arm requests")
            check(sets[-1] == sets[0] or (j < 8 and not sets[-1]), "Unequal active requests")
            counts["matched_five_windows"] += 1
            counts["matched_six_windows"] += int(sets[0] == sets[-1])
            counts["matched_six_monitor_windows"] += int(j >= 8)
        for m in ("fixed", "compact"):
            other, grow = arms[m]["lessons"][i], arms["grow"]["lessons"][i]
            counts[f"{m}_grow_different_code"] += int(other["decision"]["code"] != grow["decision"]["code"])
            counts[f"{m}_grow_different_actions"] += int(other["actions"] != grow["actions"])
            counts[f"{m}_grow_different_trace"] += int(other["trace"] != grow["trace"])
    return counts


def audit_arm(record: dict, data: dict, arm: dict, prompts: dict, saved: dict) -> Counter:
    """Rebuild published linear constraints by a full minimum-norm fit per boundary."""
    mode = arm["mode"]
    stored = {0, 1, 2} if mode == "fixed" else {0}
    awake = stored.copy()
    evidence = np.zeros(4)
    codes, rows = [], []
    weights = np.zeros((513, 60))
    counts = Counter()
    for j, item in enumerate(arm["lessons"]):
        query = prompts[record["names"][j]]
        receipt = saved["receipts"][j] if mode == "grow" else None
        try:
            code = lesson(record, data, mode, j, item, query, stored, awake, evidence, counts, receipt)
            if mode == "locked":
                check(j in (0, 2, 15) or max(item["accuracy"]) <= .5, "Missing-slot control leak")
            grade_end(data, record, j, item, query, code, len(codes), counts)
            decision = item["decision"]
            step = 0.
            if code:
                codes.append(code)
                rows.extend(np.r_[1., q.cue] for q in query[:2])
                constraints = np.stack(rows)
                labels = np.zeros((len(codes), 60))
                labels[np.arange(len(codes)), np.abs(codes)-1] = np.sign(codes)
                goal = np.repeat(labels, 2, axis=0)
                # Absolute minimum norm equals successive null-space interpolations.
                fit = np.linalg.lstsq(constraints, goal, rcond=None)[0]
                step = float(np.linalg.norm(fit-weights))
                check(np.max(np.abs(constraints @ fit-goal)) < 1e-8, "Old constraints infeasible")
                weights = fit
            check(isclose(decision["step"], step, abs_tol=1e-7, rel_tol=1e-8)
                  and 0 <= decision["drift"] <= 1e-8, "Projection step or reported drift")
            expected = (512, 512, 1) if mode == "locked" else (
                (514, 517, 1) if mode == "compact" else (1536, 1536, 3))
            check((item["train_state"], item["train_peak"], item["train_dense"]) == expected,
                  "Incorrect shadow state cost")
        except ValueError as exc:
            raise ValueError(f"{mode} lesson {j+1} — {exc}") from exc
    if mode == "grow":
        check(saved["codes"] == codes and saved["paid"] == counts["paid"]
              and saved["stored"] == sorted(stored) and saved["awake"] == sorted(awake),
              "Checkpoint final state")
        check(saved["witness"] == [w.moves.tolist() for w in data["witness"]],
              "The closure evidence is not the independent witness panel")
        check(saved["folded"] and arm["closure"] == dict(folded=True, rows=128, changed=0,
              before=512*len(stored), after=511+len(stored), peak=514+len(stored)),
              "Wrong closure receipt")
        names = [language.NAMES[record["names"][j]].lower() for j, item in enumerate(arm["lessons"])
                 if item["decision"]["code"]]
        check(saved["aliases"] == [[name] for name in names], "Unexpected extra route token")
    else:
        check(arm["closure"] is None and arm["checkpoint"] is None, "Extra release")
    compact = mode in ("compact", "grow")
    dense = 1 if compact else len(stored)
    size = 512*dense + len(stored)-dense
    cost = arm["cost"]
    check((cost["paid"], cost["dense"], cost["state"], cost["peak"]) ==
          (counts["paid"], dense, size, size+(3 if compact and len(stored) > 1 else 0)),
          "Terminal memory or payment mismatch")
    check(cost["weights"] == weights.size and cost["coefficients_bytes"] == weights.nbytes
          and cost["bindings_bytes"] == len(codes)*2*513*8 and cost["decoded"] == 96,
          "Parameter or output sizes")
    check(all(g["flips"] == 0 and 0 <= g["max_drift"] <= 1e-8 for g in arm["old"].values()),
          "Reported legacy drift")
    return counts


def audit_seed(seed: int, inputs: tuple, seen: set) -> tuple[dict, dict, Counter]:
    raw = (DATA/f"orbit_{seed}.json").read_bytes()
    record = json.loads(raw)
    check(record["seed"] == seed and (record["rules"], record["names"]) == schedule(seed),
          "Unexpected rule or name assignment")
    check(record["setup"] == hashlib.sha256((ROOT / "analysis/orbit_plan.md").read_bytes()).hexdigest(),
          "Changed plan")
    payload = (DATA/f"weave_banks_{seed}.e9").read_bytes()
    check(hashlib.sha256(payload).hexdigest() == record["root"] and len(payload) == record["source_bytes"],
          "Changed E9 parent")
    version, event, old, prompts = inputs
    source = load(payload, version)
    check(record["base_paid"] == source.paid + source.book.paid
          + source.book.base.paid + source.book.base.follow_paid, "Inherited fees")
    data = observations(seed, event, source, old, seen)
    pairs = paired(record)
    blob = (DATA/f"orbit_{seed}.e10").read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    grow = next(a for a in record["results"] if a["mode"] == "grow")
    check(grow["checkpoint"] == dict(bytes=len(blob), digest=digest)
          and hashlib.sha256(blob[32:]).digest() == blob[:32], "Publication hash")
    saved = json.loads(blob[32:])
    check(saved["root"] == record["root"] and saved["mode"] == "grow"
          and saved["schema"] == "orbit/1" and len(saved["receipts"]) == 16, "Publication metadata")
    counts = {a["mode"]: audit_arm(record, data, a, prompts, saved) for a in record["results"]}
    metrics = dict(seed=seed, sha256=hashlib.sha256(raw).hexdigest(), setup=record["setup"],
                   partial=data["partial"],
                   predecessor=record["root"], checkpoint=digest)
    return metrics, counts, pairs


def main() -> None:
    inputs = read_inputs()
    totals, comparisons = {m: Counter() for m in MODES}, Counter()
    cohort, seen = [], set()
    for seed in SEEDS:
        try:
            meta, arms, pairs = audit_seed(seed, inputs, seen)
        except ValueError as exc:
            raise ValueError(f"Seed {seed} — {exc}") from exc
        cohort.append(meta)
        comparisons.update(pairs)
        for mode in MODES:
            totals[mode].update(arms[mode])
    combined, partial = Counter(), Counter()
    for item in cohort:
        partial.update(item["partial"])
    for stats in totals.values():
        combined.update(stats)
    result = dict(status="passed", cohort=cohort, modes=totals, paired=comparisons,
                  layouts=len(seen), totals=combined, partial=partial,
                  cache=hashlib.sha256(language.CACHE.read_bytes()).hexdigest(),
                  notes=[
                      "Recreated all 240 layouts per student from draw, including 8 process, 32 "
                      "terminal, 8 closure and 192 teaching or monitoring layouts. No shared sorted "
                      "12-point prefix across any audited student or split.",
                      "Partial counts compare four-stone blocks within each student. Repeats count "
                      "extra occurrences beyond the first. End_overlap counts distinct block keys "
                      "shared by the terminal panel and other windows. Same_slot matches the same "
                      "interval. Any_slot also allows cross-interval recombination. Colored preserves "
                      "the identities of the two players. Points ignores color.",
                      "Recovered atomic predictions directly by feature differences and old E9b "
                      "readout columns. No E10 model or runner commands are used. All offers, "
                      "monitor scores, fees and selected programs use only prior paid verdicts.",
                      "Compared the four paired monitor windows for all six policies. The active "
                      "policy alone can skip late teaching masks after a verified stop criterion.",
                      "Full minimum-norm interpolation rechecks the size and feasibility of each "
                      "publication step. T, P and H actions and all process curves were rescored.",
                      "A decision can pass its monitor but fail a terminal test. Qualified means a "
                      "published decision and at least 90% terminal accuracy on both T and P.",
                  ], limitations=[
                      "Replay establishes consistency with a causal learner. It cannot prove "
                      "execution order or rule out hidden access by the original process.",
                      "The sampler and Go rules are shared with the run. Independently derived "
                      "labels and postgame replay do not replace an external Go implementation.",
                      "The 16 scenarios of a window share a physical layout. Active stopping and "
                      "program selection are conditional on the same learner's earlier evidence.",
                      "H uses the same visible name as T and P. It tests a lexical route, not a "
                      "novel name. Legacy drift uses archived counters on one 16-row layout. "
                      "Full old score trajectories, timings and actual allocator peaks are absent.",
                      "Restoring uses local parent snapshots and the frozen feature caches. The "
                      "published audit contains hashes, not these full source files."
                  ])
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(result["layouts"], result["paired"], result["totals"])
    for mode, counts in totals.items():
        print(mode, counts)


if __name__ == "__main__":
    main()
