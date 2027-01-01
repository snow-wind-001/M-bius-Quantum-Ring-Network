"""Replay old E26 without giving reference responses to the new online student."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.buoyant_scale import FILE, OUT, ROOT, bank, game, lock, materials, student
from mqr.studies.buoyant_scale_snapshot import dump,restore


class Interrupted:
    """Restart the whole state machine after selected offers, before receipt delivery."""
    def __init__(self, mode: str):
        self.s = student(mode)
        self.counts = dict(initial=0,opening=0,pending=0,frozen=0,accepted=0)
        self.mode = mode
        self.checkpoint("initial")

    def __getattr__(self, key):
        return getattr(self.s,key)

    def checkpoint(self, when: str) -> None:
        snapshot = dump(self.s)
        other = restore(snapshot,bank() if self.mode=="shared" else None)
        if dump(other)!=snapshot:
            raise AssertionError("Checkpoint bytes changed")
        self.s = other
        self.counts[when] += 1

    def act(self, menus: list) -> object:
        out = self.s.act(menus)
        if self.do_interrupt and out.ask is not None:
            self.checkpoint("pending")
            self.do_interrupt = False
        return out


def replay(seed: int, mode: str = "shared") -> tuple:
    lessons,x,tests,limits = materials(seed)
    s = Interrupted(mode)
    ledger,blind = [],[]
    active = []
    goal = np.array([c.task.lags for c in lessons])
    digest = sha256()
    for i,c in enumerate(lessons):
        if c.kind=="change":
            active.remove(c.source)
        s.begin(x[i],limits[i])
        s.do_interrupt = i%17==0 or c.kind=="change"
        if s.do_interrupt:
            s.checkpoint("opening")
        curve = [int(s.q==c.task.lags)]
        hits = 0
        for j in range(3):
            rec,h,bits = game(s,c.task,seed*500+i*3+j)
            digest.update(json.dumps(rec,separators=(",",":")).encode())
            hits += h
            curve.extend(map(int,bits))
        s.finish()
        if i%11==0 or c.kind=="change":
            s.checkpoint("accepted" if s.accepted else "frozen")
        ledger.append(dict(fee=s.n,accepted=int(s.accepted),curve="".join(map(str,curve)),
                           formal=int(s.q==c.task.lags),hits=hits,log_e=s.evidence,lost=0))
        active.append(i)
        for j,q in zip(active,(s.infer(x[active])==goal[active]).all(axis=1)):
            ledger[j]["lost"] = max(ledger[j]["lost"],ledger[j]["formal"]-int(q))
        if i+1==len(lessons) or lessons[i+1].stage!=c.stage:
            blind.append({k:"".join(map(str,(s.infer(u)==y).all(1).astype(int))) for k,(u,y) in tests.items()})
    return seed,dict(fees=s.meter["paid"],digest=digest.hexdigest(),ledger=ledger,blind=blind,
                     weights=s.credit.tolist(),checkpoints=s.counts,snapshot=len(dump(s.s)))


def main() -> None:
    ref = OUT/"sounder_study.json"
    source = json.loads(ref.read_text())
    assert source["inputs"]==lock()
    bank()
    tests = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed,trial in pool.map(replay,range(26101,26133)):
            old = source["rows"][str(seed)]["learn"]
            assert len(old["ledger"])==len(trial["ledger"])==116
            mismatch = [(i,k) for i,(a,b) in enumerate(zip(trial["ledger"],old["ledger"]))
                        for k in a if a[k]!=b[k]]
            assert not mismatch,(seed,mismatch[:3])
            assert old["digest"]==trial["digest"] and old["fees"]==trial["fees"]
            assert old["blind"]==trial["blind"] and old["credit"]==trial["weights"]
            del trial["ledger"],trial["blind"],trial["weights"]
            tests[seed] = trial
            print(seed,trial["fees"],flush=True)
    fresh = json.loads(FILE.read_text())
    for seed,group in fresh["rows"].items():
        for mode in ("replay","shared"):
            for key in ("ledger","blind","weights","old","digest"):
                assert group[mode][key]==group["original"][key],(seed,mode,key)
    files = (FILE,ref,Path(__file__),ROOT/"analysis/buoyant_scale_verify_plan.md",
             ROOT/"mqr/studies/buoyant_scale_snapshot.py",ROOT/"mqr/studies/buoyant_scale.py")
    hashes = {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in files}
    out = dict(inputs=hashes,rows=tests,paid=sum(t["fees"] for t in tests.values()),
               counts={k:sum(t["checkpoints"][k] for t in tests.values())
                       for k in tests[26101]["checkpoints"]})
    (OUT/"buoyant_scale_verify.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()

