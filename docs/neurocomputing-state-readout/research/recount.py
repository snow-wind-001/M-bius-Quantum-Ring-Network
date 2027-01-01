"""Regenerate the numerical figure data and a descriptive reanalysis of Study 1b.

Run with Python 3.10+ from the extracted supplement. Only the standard library
is needed. Inputs are recorded correlations from the first update. This script
does not call the learner, fit parameters or select examples.
"""
from collections import Counter
from fractions import Fraction
import gzip
import csv
import json
from math import comb, factorial
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
INPUT = HERE / "analysis" / "results"
if not INPUT.exists():
    INPUT = HERE.parents[2] / "analysis" / "results"
EXPORT = HERE / "figure-data"
EXPORT.mkdir(exist_ok=True)


def read(name: str) -> dict:
    return json.loads((INPUT / (name + ".json")).read_text())


def save(name: str, fields: str, rows: list) -> None:
    with (EXPORT / (name + ".csv")).open("w", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)


def contrast() -> None:
    """An exact pair test in integer arithmetic, white-box and post hoc."""
    data = read("readout_pairs")
    seeds = data["records"]
    assert len(seeds) == len(set(s["seed"] for s in seeds)) == 32
    signs = [[2*((w >> i) & 1)-1 for i in range(12)] for w in range(4096)]
    features = [x + [a*b for a in x[:6] for b in x[6:]] for x in signs]
    rows = []
    split = []
    for v in read("readout_go_correlations")["streams"]:
        with gzip.open(INPUT/"readout_go"/(str(v["seed"])+".json.gz"),"rt") as f:
            row = json.load(f)
        result = row["runs"]["balanced"]["combined"]
        decision = result["decisions"][4*row["order"].index("D")]
        split.append(dict(rule=row["rule"], seed=v["seed"], runs={"split":dict(
            correlation=v["balanced"], metrics={"D_growth":decision["new"],
                                               "joint":result["result"]["joint"]})}))
    for j, arm in enumerate(("complete", "a", "b", "product", "split")):
        for s in (split if arm=="split" else seeds):
            record = s["runs"][arm]
            stat = record["correlation"]
            target = stat["target"]
            i, k = divmod(target-12, 6)
            assert [i, k] == s["rule"][2:]
            c = [round(q*16) for q in stat["c"]]
            assert [q/16 for q in c] == stat["c"] and c[target] == 16
            assert sum(u*u for u in c)/256-1 == stat["energy"]
            terms = [(l, a) for l, a in enumerate(c) if a]
            score = [sum(x[l]*a for l, a in terms) for x in features]
            correct = [(v > 0) == (x[target] > 0) for x, v in zip(features, score)]
            both = [sum(ok and correct[w ^ (1 << axis)]
                        for w, ok in enumerate(correct))/4096 for axis in (i,6+k)]
            # Equivalent even/odd decomposition along each intervention axis.
            for axis, accuracy in zip((i,6+k), both):
                hits = 0
                for w, x in enumerate(features):
                    if x[target] > 0:
                        a, b = score[w], score[w ^ (1 << axis)]
                        law = a-b > -(a+b) and a-b >= a+b
                        hits += law
                assert hits == 2048*accuracy
            passed = min(both) >= .80
            m = record["metrics"]
            rows.append((s["seed"], arm, j, stat["energy"], sum(correct)/4096, *both,
                         min(both), int(passed), int(m["D_growth"]), int(m["joint"])))
        current = rows[-32:]
        assert sum(t[-1] for t in current) == (3 if arm=="split" else data["summary"][arm]["events"]["joint"])
        print(arm, "energy, point, pair a/b, minimum", [round(mean(t[z] for t in current),6)
              for z in range(3,8)], "raw passes, admits, disagree",
              sum(t[8] for t in current), sum(t[9] for t in current),
              sum(t[8]!=t[9] for t in current))
    save("pairs", "seed group position energy point pairA pairB pairMin rawPass admitted joint", rows)
    panels = []
    for j in range(1, 4):
        group = sorted((r for r in rows if r[2]==j), key=lambda r:(r[7],r[0]))
        panels.extend((k+34*(j-1),100*r[7],r[9],r[0]) for k,r in enumerate(group,1))
    for flag, name in enumerate(("declined", "admitted")):
        save(name, "rank rate decision seed", [p for p in panels if p[2] == flag])
    save("group-means", "group theory observed admitted",
         [(j, v, mean(t[3] for t in rows if t[2]==j), sum(t[9] for t in rows if t[2]==j))
          for j, v in enumerate((0,5/8,5/8,35/8))])


def lengths() -> None:
    math = read("readout_math")
    cap = read("readout_capacity")
    rows = []
    for n in range(6,13):
        u = math["base"][n-6]
        assert u["distinct"] == 2**(12-n)*3**(n-6)
        rows.append((n, 100*u["word"],100*sum(comb(n,j) for j in range(7))/2**n))
    save("capacity", "n base affine", rows)
    keys = ("12/dual/mixed","12/dual/blocked","12/base/mixed","12/register/mixed")
    traces = [[s["runs"][k]["trace"] for s in cap["seeds"]] for k in keys]
    lines = []
    for j in range(33):
        assert all(t[j]["t"]==16*j for group in traces for t in group)
        row = [100*mean(t[j]["word"] for t in group) for group in traces]
        assert row[0]==row[-1]
        lines.append((16*j,*row))
    save("recall", "labels mixed blocked base register", lines)
    data = read("bridge_capacity_audit")
    assert [v["states"] for v in data["rings"].values()] == [729,4096,4096]
    save("arithmetic", "length total maximal accuracy",
         [(u["length"],u["total"],u["correct"],100*u["correct"]/u["total"]) for u in data["ma"]])
    assert (factorial(36)**2-1).bit_length()==277


def distribution() -> None:
    """Exact population law for the raw correlation score, not the deployed branch."""
    five = {2*i-5:comb(5,i) for i in range(6)}
    rows = []
    for name in ("axis","product"):
        base = Counter()
        if name == "axis":
            base.update(five)
        else:
            for u, a in five.items():
                for v, b in five.items():
                    base[u+v+u*v] += a*b
        dist = Counter({0:1})
        for sign in [1,-1]*4:
            nxt = Counter()
            for t,a in dist.items():
                for v,b in base.items():
                    nxt[t+sign*v] += a*b
            dist = nxt
        assert all(dist[t]==dist[-t] for t in dist)
        total=sum(dist.values())
        moment=Fraction(sum(t*t*w for t,w in dist.items()),total*64)
        assert moment == (Fraction(5,8) if name=="axis" else Fraction(35,8))
        pair = Fraction(sum(w for t,w in dist.items() if -8<t<=8),total)
        print(name, "theory on controlling axis", pair, float(pair))
        for t,w in sorted(dist.items()):
            rows.append((name,t,w,total,w/total))
    save("laws", "group numerator multiplicity outcomes probability",rows)


if __name__ == "__main__":
    contrast()
    lengths()
    distribution()
