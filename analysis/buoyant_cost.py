"""E27 post hoc accounting. Uses only the frozen action ledger and previous audit."""
from hashlib import sha256
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(OUT.parents[1]))
from experiments.buoyant_study import schedule

ARMS = ("guard", "late", "resolved", "local")
KINDS = ("novel", "recombine", "return")
STAGES = ("s0", "s1", "s2", "s3")
BUDGETS = (0, 1, 2, 4, 8, 16, 32)


def grade(r: dict, scores: np.ndarray) -> dict:
    """First and stable N80 on the observed charged path. 33 denotes failure."""
    assert len(r["path"]) == r["paid"] + 1 <= 33 and len(r["widths"]) == 2
    ok = scores[r["code"], r["path"]].min(1) >= .8
    first = int(ok.argmax()) if ok.any() else 33
    stay = int(np.flatnonzero(~ok)[-1])+1 if not ok.all() else 0
    if not ok[-1]:
        stay = 33
    return dict(paid=r["paid"], online=r["hits"]/32, first=first, stay=stay,
                slots=sum(r["widths"])/2, full=r["widths"].count(32)/2,
                zero=int(not r["paid"]), changed=int(first != stay),
                **{f"{label}{b}": int(v <= b) for label, v in
                   (("first", first), ("stay", stay)) for b in BUDGETS})


def select(ledger: list, segment: str) -> list:
    prefix, _, kind = segment.partition("/")
    if kind.startswith("both_"):
        return [r for r in ledger if kind in r["both"]]
    return [r for r in ledger if (prefix == "all" or prefix == f"s{r['stage']}"
            or (prefix == "common" and r["stage"] > 0))
            and (not kind or kind == r["kind"] or (kind == "new" and r["kind"] != "return"))]


def matrix(groups: list) -> dict:
    """A course mean per student, except spend and n which are student totals."""
    assert all(groups)
    return dict(n=np.array([len(g) for g in groups]),
                spend=np.array([sum(r["paid"] for r in g) for g in groups]),
                **{k: np.array([np.mean([r["grade"][k] for r in g]) for g in groups])
                   for k in groups[0][0]["grade"]})


def interval(v: np.ndarray, w: np.ndarray, den: np.ndarray | None = None) -> list | None:
    if den is None:
        den = np.ones(len(v))
    if not den.sum():
        return None
    x, n = w @ v, w @ den
    return [float(v.sum()/den.sum()), *np.quantile(x[n > 0]/n[n > 0], [.025, .975]).tolist()]


def gain(g: list, c: list, key: str, w: np.ndarray) -> dict:
    """Pair courses before conditioning. Cluster the weighted ratio by student."""
    saved = []
    for a, b in zip(g, c, strict=True):
        assert [r["i"] for r in a] == [r["i"] for r in b]
        x, y = (np.array([r["grade"][key] for r in z]) for z in (a, b))
        valid = (y > 0) & (y < 33) & (x < 33)
        savings = (y[valid]-x[valid])/y[valid]
        saved.append([len(x), valid.sum(), (y == 0).sum(), (y == 33).sum(),
                      ((x == 33) & (y > 0) & (y < 33)).sum(), savings.sum()])
    a = np.asarray(saved)
    assert np.all(a[:, 0] == a[:, 1:5].sum(1))
    n = a[:, 1]
    return dict(zip(("courses", "eligible", "control_zero", "control_fail",
                     "guard_fail_after_filters"), a[:, :5].sum(0).astype(int).tolist()),
                students=int((n > 0).sum()), nonempty_draws=int((w @ n > 0).sum()),
                pooled=interval(a[:, 5], w, n),
                student_mean=interval(a[:, 5]/np.maximum(n, 1), w, n > 0))


def main() -> None:
    src, audit = (OUT/f"buoyant_guard{s}.json" for s in ("", "_check"))
    data, old = json.loads(src.read_bytes()), json.loads(audit.read_bytes())
    digest = sha256(src.read_bytes()).hexdigest()
    assert digest == old["sha256"]
    scores, rows = np.asarray(data["scores"]), list(data["rows"].values())
    n = len(rows)
    assert n == 32
    draws = np.random.default_rng(17771).integers(n, size=(10000, n))
    w = np.array([np.bincount(i, minlength=n) for i in draws], dtype=float)
    for filename in ("experiments/buoyant_study.py", "mqr/studies/buoyant_words.py"):
        assert data["inputs"][filename] == sha256((OUT.parents[1]/filename).read_bytes()).hexdigest()
    exposure = {}
    for seed, row in data["rows"].items():
        lessons, _ = schedule(int(seed))
        seen, visited, classification, full = set(), set(), {}, set()
        for i, t in enumerate(lessons):
            fresh = len(set(t.text)-full)
            full.update(t.text)
            if not t.stage:
                continue
            missing = len(set(t.text)-seen)
            category = f"{t.kind}_{missing}" if t.kind != "return" else (
                "return_repeat" if t.code in visited else "return_first")
            if t.kind == "return":
                tag = "both_repeat" if t.code in visited else "both_asymmetric_return"
            elif t.kind == "recombine":
                tag = "both_known" if not missing else "both_asymmetric"
            else:
                tag = f"both_new{fresh}"
            classification[i] = [tag]
            exposure.setdefault(category, []).append((seed, i))
            seen.update(t.text)
            visited.add(t.code)
        for arm in ARMS:
            obj = row[arm]
            ledger = obj["ledger"]
            ref = row["guard"]["ledger"][15 if arm == "late" else 0:]
            for r, t in zip(ledger, ref, strict=True):
                assert all(r[k] == t[k] for k in ("i", "stage", "kind", "code"))
                lesson = lessons[r["i"]]
                assert (lesson.stage,lesson.kind,lesson.code) == (r["stage"],r["kind"],r["code"])
                r["grade"] = grade(r, scores)
                r["both"] = classification.get(r["i"], [])
            assert obj["count"]["paid"] == sum(r["paid"] for r in ledger)
            assert obj["count"]["slots"] == sum(sum(r["widths"]) for r in ledger)
    result = dict(sha256=digest, audit_sha256=sha256(audit.read_bytes()).hexdigest(),
                  seeds=list(data["rows"]), bootstrap=[17771, 10000], segments={}, costs={})
    result["exposure"] = {}
    for cat, ids in exposure.items():
        e = result["exposure"][cat] = dict(n=len(ids), students=len(set(i for i, _ in ids)))
        for a in ARMS:
            grades = [data["rows"][seed][a]["ledger"][i-(15 if a=="late" else 0)]["grade"]
                      for seed, i in ids]
            e[a] = {k: sum(t[k] for t in grades) for k in ("first0", "first32", "paid", "stay32")}
    for segment in ["all", "common", *STAGES]:
        tags = ["", "/new"]
        if segment in ("all", "common"):
            tags.extend(f"/{k}" for k in KINDS)
        if segment == "common":
            tags.extend(("/both_known", "/both_repeat", "/both_asymmetric", "/both_asymmetric_return"))
            for i in range(1, 4):
                cat = f"common/both_new{i}"
                groups = [select(row["guard"]["ledger"], cat) for row in rows]
                if sum(map(len,groups)):
                    e = result["exposure"][f"full_novel_{i}"] = dict(n=sum(map(len,groups)),students=sum(map(bool,groups)))
                    for a in ARMS:
                        grades = [r["grade"] for row in rows for r in select(row[a]["ledger"], cat)]
                        e[a] = {k: sum(t[k] for t in grades) for k in ("first0", "first32", "paid", "stay32")}
        for tag in tags:
            name = segment + tag
            arms = [a for a in ARMS if a != "late" or segment != "s0"]
            groups = {a: [select(row[a]["ledger"], name) for row in rows] for a in arms}
            m = {a: matrix(groups[a]) for a in arms}
            summary = {a: {k: interval(v, w) for k, v in metrics.items()} for a, metrics in m.items()}
            counts = {a: dict(courses=int(v["n"].sum()), hits=int((v["n"]*v["first32"]).sum().round()),
                              stable=int((v["n"]*v["stay32"]).sum().round()),
                              spend=int(v["spend"].sum())) for a, v in m.items()}
            pair = {}
            for a in arms[1:]:
                if segment == "all" and a == "late":
                    continue
                pair[a] = dict(delta={k: interval(m["guard"][k]-v, w) for k, v in m[a].items()},
                               **{k: gain(groups["guard"], groups[a], k, w) for k in ("first","stay")})
            result["segments"][name] = dict(mean=summary, counts=counts, pair=pair)
    for a in ARMS:
        totals = []
        for row in rows:
            x = row[a]
            totals.append(dict(total=x["count"]["paid"], time=x["elapsed"],
                payload=x["exams"][-1]["payload"], slots=x["count"]["slots"]/x["count"]["games"],
                audited=x["count"]["audited"], games=x["count"]["games"],
                **{f"bytes{s['stage']}": s["payload"] for s in x["exams"]}))
        rec = result["costs"][a] = {k: interval(np.array([t[k] for t in totals]), w) for k in totals[0]}
        for key in ("time","slots","payload","total"):
            assert np.isclose(rec[key][0], old["stats"][a][key][0])
        for key in ("paid","first","stay","online","first0","stay32"):
            value = result["segments"]["all/new"]["mean"][a][key][0]
            assert np.isclose(value, old["stats"][a][key][0])
        if a != "guard":
            value = result["segments"]["common"]["pair"][a]["delta"]["spend"][0]
            assert np.isclose(value, old["contrasts"][a]["delta"]["rest"][0])
    result["payback"] = {}
    for k in range(1, 4):
        def spend(a, b):
            return np.array([sum(r["paid"] for r in row[a]["ledger"] if b <= r["stage"] <= k)
                             for row in rows])
        result["payback"][k] = {}
        for b, label in enumerate(("including_first","common")):
            v = spend("guard", b)-spend("late", b)
            result["payback"][k][label] = dict(delta=interval(v,w), cheaper=int((v<0).sum()),
                                               equal=int((v==0).sum()), dearer=int((v>0).sum()))
    (OUT/"buoyant_cost.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main()
