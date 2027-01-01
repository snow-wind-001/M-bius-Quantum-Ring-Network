"""Post-hoc ablation of the cold pause on independent, fully played openings."""
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from analysis.sail_summary import paired
from experiments.inlet_study import white
from experiments.lagoon_study import menus
from experiments.shore_go import prefix
from experiments.sounder_scale import OUT, ROOT, curriculum, label
from mqr.studies.sounder_scale import Controller

ARMS = ("review","retry","instant")


class Retry(Controller):
    def _resume(self, outcome: str) -> None:
        super()._resume(outcome)
        if outcome=="rejected" and self.current<0:
            self.r.mode = "learn"
            self.r.pause = 0


def run(seed: int, arm: str) -> dict:
    s = Retry() if arm=="retry" else Controller(arm)
    x,order = curriculum(seed)
    cue = x[6]
    _,_,gold,stale = next(row for row in order if row[0]==6)
    assert stale!=gold
    trace = []
    for turn in range(9):
        rng = random.Random(88179*seed+turn)
        tape = random.Random(seed*10983+turn)
        board = prefix(rng)
        s.begin(cue)
        for p in board.move_history:
            s.observe(p)
        paid = hits = 0
        for _ in range(16):
            pairs = menus(board,rng)
            o = s.act(pairs)
            move = pairs[0][o.action]
            board.play(move)
            w = white(board,rng,None)
            board.play(w)
            history = board.move_history[:-2]
            hits += int(o.action==label(gold,history,pairs[0],0))
            flip = int(tape.random()<.06)
            y = None
            if o.ask is not None:
                source = stale if turn<2 else gold
                y = bool(o.guess==(label(source,history,pairs[o.ask],0)^flip))
                paid += 1
            s.observe(move)
            s.observe(w)
            s.receipt(y)
        board.play(100)
        board.play(100)
        assert board.game_over and len(board.move_history)==66
        trace.append(dict(final=s.current,event=s.result,paid=paid,hits=hits,stage=s.stage))
    measured = dict(fifth=int(trace[4]["final"]==gold),last=int(trace[-1]["final"]==gold),
                    stale=int(any(r["final"]==stale for r in trace)),
                    wrong=int(any(r["final"] not in (-1,gold) for r in trace)),
                    hits=sum(r["hits"] for r in trace)/144,paid=sum(r["paid"] for r in trace),
                    checks=s.cost["check"],watch=s.cost["watch"],learn=s.cost["learn"])
    return dict(gold=gold,stale=stale,trace=trace,stats=measured)


def main() -> None:
    records = {s:{arm:run(s,arm) for arm in ARMS} for s in range(26601,26665)}
    for group in records.values():
        for a,b in zip(group["review"]["trace"],group["retry"]["trace"]):
            assert a==b
            if a["event"]=="rejected":
                break
    keys = records[26601]["review"]["stats"]
    means = {arm:{k:float(np.mean([r[arm]["stats"][k] for r in records.values()])) for k in keys}
             for arm in ARMS}
    diff = {arm:{k:paired([r["retry"]["stats"][k]-r[arm]["stats"][k] for r in records.values()])
                 for k in keys} for arm in ("review","instant")}
    paths = [ROOT/"analysis/sounder_scale_retry_plan.md",Path(__file__),
             ROOT/"mqr/studies/sounder_scale.py",ROOT/"experiments/sounder_scale.py"]
    study = dict(inputs={str(q.relative_to(ROOT)):sha256(q.read_bytes()).hexdigest() for q in paths},
                 means=means,diff=diff,rows=records)
    print(means)
    OUT.with_name("sounder_scale_retry.json").write_text(json.dumps(study,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()

