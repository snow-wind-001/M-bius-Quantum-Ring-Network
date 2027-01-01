"""Audit separate validation games, fees, actual shallow deployment and old-key conflict."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from experiments.shoal_scale import stream
from experiments.sounder_scale import OUT, ROOT, curriculum, run
from mqr.studies.lagoon_agent import encode
from mqr.studies.sounder_scale import Memory


def conflict() -> dict:
    """The two conflicting E25 inputs, with exactly the labels proposed online there."""
    items = stream(25517)[0]
    a,b = [encode(items[j].text) for j in (8,13)]
    assert (a[0]==b[0]).all() and items[13].code()==335
    proof = {}
    for name in ("review","global","lookup"):
        m = Memory(name)
        old = m.write(7,a)
        other = m.write(335,b)
        assert m.read(old,a)==7 and (other is None)==(name=="global")
        if other is not None:
            assert m.read(other,b)==335
        proof[name] = dict(retained=m.read(old,a),new=m.read(other,b) if other is not None else None,
                           overrides=m.patches)
    return proof


def check_holdout(g: dict) -> bool:
    """Independent product likelihood and wins on the prospective confirmation only."""
    odds = 1.
    gap = 0
    passed = False
    assert len(g["proof"])==g["paid"]<=12
    for code in g["proof"]:
        assert not passed and 0<=code<4
        ok = code%2
        odds *= 1.88 if ok else .12
        if code>=2:
            gap += 1 if ok else -1
        passed = odds>=16 and (g["before"]<0 or gap>=3)
    assert passed==(g["event"] in ("accept","blocked"))
    assert passed or len(g["proof"])==12
    return passed


def audit(row: dict, arm: str, counts: Counter) -> None:
    stats,records,logs = row["stats"],row["phases"],row["games"]
    assert len(records)==45
    counts["courses"] += len(records)
    assert stats["cost"]==sum(stats[k] for k in ("learn","watch","check"))
    assert stats["cost"]==sum(r["paid"] for r in records)
    assert stats["cost"]<=315*16
    counts["purchased"] += stats["cost"]
    counts["games"] += 315
    if not logs:
        return
    counts["logged"] += len(logs)
    assert len(logs)==315 and sum(g["paid"] for g in logs)==stats["cost"]
    assert abs(sum(g["hits"] for g in logs)-stats["live"]*315*16)<1.e-6
    for i in range(9):
        seq = [g for g in logs if g["i"]==i]
        assert len(seq)==35
        for j,g in enumerate(seq):
            assert g["before"]==(-1 if j==0 else seq[j-1]["after"])
            assert g["paid"]<=16
            if g["stage"]=="check":
                assert j>0 and seq[j-1]["event"] in ("propose","alarm")
                assert seq[j-1]["next_candidate"]==g["nominee"]
                counts["holdouts"] += 1
                ok = check_holdout(g)
                counts["passed"] += ok
                good = g["nominee"]==g["gold"]
                counts[("good" if good else "bad")+("_pass" if ok else "_reject")] += 1
                if i==6 and j==2 and g["nominee"]==seq[0]["reported"]:
                    counts["transient_held"] += 1
                    counts["transient_reject"] += int(not ok)
            if i==6 and j<2 and g["after"]==seq[0]["reported"]:
                counts["transient_registered"] += int(g["before"]!=g["after"])
        for wave in range(5):
            phase = [g for g in seq if g["w"]==wave]
            r = records[5*i+wave]
            assert r["end"]==phase[-1]["after"]
            assert r["gold"]==phase[-1]["gold"]
            assert r["paid"]==sum(g["paid"] for g in phase)
            counts["hits"] += sum(g["hits"] for g in phase)
            if i<4 and wave>0 and 0<=r["gold"]<16:
                counts["short_transitions"] += 1
                counts["short_right"] += r["right"]
                counts["short_entered_deep"] += int(r["start"]>=16)
                for n,g in enumerate(phase):
                    if g["before"]<16 or g["after"]!=r["gold"] or g["event"]!="accept":
                        continue
                    counts["deep_to_short"] += 1
                    if n+1<len(phase):
                        nxt = phase[n+1]
                        assert nxt["before"]==g["after"] and nxt["stage"]=="watch"
                        assert nxt["slots"]==64*(8 if g["after"]<8 else 16)
                        counts["physical"] += 1
                        counts["physical_hits"] += nxt["hits"]
                    break
        if i==7 and seq[4]["after"]==seq[0]["reported"]:
            counts["stale_registered"] += 1
            counts["repair_first"] += records[36]["right"]
            counts["repair_last"] += records[39]["right"]


def main() -> None:
    proof = dict(conflict=conflict())
    for suffix in ("","_return"):
        path = OUT.with_name("sounder_scale"+suffix+".json")
        data = json.loads(path.read_text())
        for f,h in data["inputs"].items():
            assert sha256((ROOT/f).read_bytes()).hexdigest()==h
        counts = {arm:Counter() for arm in data["means"]}
        for record in data["rows"].values():
            for arm,row in record.items():
                audit(row,arm,counts[arm])
            if not suffix:
                assert all(record["review"]["history"]==record[m]["history"]
                           for m in ("fifo","fixed","lookup"))
        if not suffix:
            first = run(26501,"review",curriculum(26501))
            original = data["rows"]["26501"]["review"]
            assert first["history"]==original["history"] and first["games"]==original["games"]
        proof["additional" if suffix else "primary"] = dict(counts=counts,source=sha256(path.read_bytes()).hexdigest())
    print(proof)
    OUT.with_name("sounder_scale_verify.json").write_text(json.dumps(proof,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

