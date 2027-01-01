"""Same-seed engineering replay of the exact shortcut, with no changes to E26/27."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from analysis.sail_summary import paired
from experiments import buoyant_scale as base
from experiments import buoyant_scale_cost as cost
from mqr.studies.buoyant_scale_speed import LeanSelector
from mqr.studies.buoyant_scale_snapshot import dump


def create(name: str) -> LeanSelector:
    return LeanSelector(catalog=base.bank())


def collect(seed: int) -> tuple:
    with patch.object(base,"student",create):
        row = base.run(seed,"lean",base.materials(seed))
    return seed,row


def main() -> None:
    data = json.loads(base.FILE.read_text())["rows"]
    prior = base.OUT/"buoyant_scale_cost.json"
    first = base.SEEDS.start
    base.bank()
    s = create("lean")
    x = base.materials(first)[1][0]
    s.begin(x,24)
    assert dump(LeanSelector.resume(dump(s),base.bank()))==dump(s)
    rows = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed,row in pool.map(collect,base.SEEDS):
            ref = data[str(seed)]["original"]
            for k in ("digest","ledger","weights","old","blind"):
                assert row[k]==ref[k],(seed,k)
            rows[seed] = dict(digest=row["digest"],stats=row["stats"])
            print(seed,round(row["stats"]["wall"],4),flush=True)
    with patch.object(cost,"student",create):
        measured = cost.profile("lean",first,data[str(first)]["original"])
    assert measured["state_path"]==json.loads(prior.read_text())["scores"]["original"]["state_path"]
    stats = {k:paired([r["stats"][k] for r in rows.values()]) for k in ("wall","begin","lookup")}
    files = (base.FILE,prior,base.ROOT/"analysis/buoyant_scale_speed_plan.md",Path(__file__),
             base.ROOT/"mqr/studies/buoyant_scale_speed.py")
    result = dict(rows=rows,stats=stats,sample=measured,
                  inputs={str(p.relative_to(base.ROOT)):sha256(p.read_bytes()).hexdigest() for p in files})
    (base.OUT/"buoyant_scale_speed.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()

