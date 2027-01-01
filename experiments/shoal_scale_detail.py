"""Additional counts for the causal budget, fixed-tape and state-release comparisons."""
from hashlib import sha256
import json

from analysis.sail_summary import paired
from experiments.shoal_scale import ARMS, OUT


def compute(data: dict) -> dict:
    students = data["rows"]
    counts,curves = {},{}
    for method in ARMS:
        lessons = [q for r in students.values() for q in r[method]["rec"]]
        counts[method] = {}
        for g in "ABMN":
            subset = [q for q in lessons if q["g"]==g]
            counts[method][g] = dict(size=len(subset),
                                    freeze=sum(q["committed"]<0 for q in subset),
                                    correct=sum(q["committed"]==q["gold"] for q in subset))
        subset = [q for q in lessons if q["g"]!="N"]
        curves[method] = {n:sum(r["committed"]==r["gold"] and r["paid"]<=n for r in subset)
                          for n in (16,24,32,48)}
    diff = {}
    for a,b in (("live","lookup"),("dynamic","cold")):
        key = a+"_minus_"+b
        diff[key] = {q:paired([r[a]["summary"][q]-r[b]["summary"][q] for r in students.values()])
                     for q in ("paid","rule_paid","M_paid","M_right","early_paid","late_paid",
                               "rule_right","live","old","sealed")}
        diff[key]["late_minus_early"] = paired([
            r[a]["summary"]["late_paid"]-r[a]["summary"]["early_paid"]
            -r[b]["summary"]["late_paid"]+r[b]["summary"]["early_paid"] for r in students.values()])
    return dict(counts=counts,curves=curves,diff=diff,source=sha256(OUT.read_bytes()).hexdigest())


if __name__=="__main__":
    result = compute(json.loads(OUT.read_text()))
    OUT.with_name("shoal_scale_detail.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

