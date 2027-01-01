"""Independent common-action, common-label bank to eliminate endogenous stopping."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from analysis.sail_summary import paired
from experiments.inlet_study import white
from experiments.keel_play import closest
from experiments.lagoon_study import menus
from experiments.shoal_scale import OUT, ROOT, read_all, stream
from experiments.shoal_scale_verify import independent
from experiments.shore_go import prefix
from mqr.studies.lagoon_agent import encode
from mqr.studies.shoal_scale import Offer, Selector, alternatives, answer, fingerprint

SEEDS = range(25541,25573)
MODES = ("dynamic","cold")
EVEN = sum(1<<(2*i) for i in range(32))


class Passive(Selector):
    """Ask externally prescribed menu zero while the registration race is open."""
    def act(self, menus: list[tuple[int,int]]) -> Offer:
        if self.code is not None:
            return super().act(menus)
        if self.pending is not None or self.moves!=32+2*self.step or self.step>=16:
            raise ValueError("Incomplete action")
        trial = self.trials[self.tag]
        self.step += 1
        self.meter["actions"] += 1
        v = self.state.votes(menus[0])
        action = answer(v,int(trial.ev.mass[:8].argmax()))
        self.pending = v,alternatives([v],32)[0],0
        return Offer(action,0,0)


def run(seed: int) -> tuple:
    items,order,_ = stream(seed)
    keys = np.stack([encode(t.text) for t in items])
    tags = [fingerprint(k) for k in keys]
    students = {mode:Passive(mode) for mode in MODES}
    ledger = [dict(events=[],g=t.kind,gold=t.code()) for t in items]
    lost = dict.fromkeys(MODES,0)
    old = dict.fromkeys(MODES,0)
    digest = sha256()
    for turn,(idx,back) in enumerate(order):
        item = items[idx]
        entry = ledger[idx]
        rng = random.Random(827813*seed+turn)
        flips = random.Random(870007*seed+turn)
        board = prefix(rng)
        digest.update(bytes(board.move_history))
        for m,s in students.items():
            if not entry["events"] and m=="dynamic":
                entry["marginal"] = s.prior(keys[idx])[0].tolist()
            s.begin(keys[idx])
            for p in board.move_history:
                s.observe(p)
        for _ in range(16):
            choices = menus(board,rng)
            offers = {m:s.act(choices) for m,s in students.items()}
            p = choices[0][0]
            board.play(p)
            reply = white(board,rng,None)
            board.play(reply)
            coin,noise = flips.randrange(2),flips.random()<.06
            h = board.move_history[:-2]
            truth = item.answer(h,choices[0],coin)
            if not back:
                y = truth^int(noise)
                bitmap = sum(closest(h,choices[0],k)<<(2*k) for k in range(32))
                entry["events"].append([32,format(bitmap,"x"),y,0])
                digest.update(bytes([y]))
            digest.update(bytes([p,reply]))
            for m,s in students.items():
                offer = offers[m]
                if back:
                    assert offer.ask is None
                    old[m] += int(offer.action==truth)
                if offer.ask is not None:
                    assert offer.ask==0 and (s.pending[0]&EVEN)==bitmap
                    trial = s.trials[s.tag]
                s.observe(p)
                s.observe(reply)
                s.receipt(bool(y==0) if offer.ask is not None else None)
                if offer.ask is not None and s.code is not None:
                    entry[m] = [s.code,trial.ev.paid]
                    for row,code in zip(ledger,read_all(s,keys,tags)):
                        if m in row:
                            lost[m] |= int(row[m][0]!=code)
        board.play(100)
        board.play(100)
        assert board.game_over and len(board.move_history)==66
    summaries = {}
    for m,s in students.items():
        assert not s.trials
        qualified = 0
        for row in ledger:
            row["paid"] = len(row["events"])
            assert row["paid"]==48
            cert = independent(row,m=="dynamic")
            if cert[0]>=0 and row[m][0]<0:
                qualified += 1
            else:
                assert row[m]==[cert[0],min(48,cert[1])]
        assert qualified==s.meter["blocked"]
        stats = dict(used=s.meter["paid"],old=old[m]/(108*16),loss=lost[m],blocked=qualified)
        for label,kinds in (("rule","ABM"),("M","M"),("N","N"),("early","ABM"),("late","ABM")):
            rows = [r for r in (ledger[:18] if label=="early" else ledger[-18:] if label=="late"
                                else ledger) if r["g"] in kinds]
            values = np.array([r[m][1] if r[m][0]==r["gold"] else 49 for r in rows])
            stats[label+"_paid"] = sum(r[m][1] for r in rows)/len(rows)
            stats[label+"_capped"] = float(values.mean())
            for n in (16,24,32,48):
                stats[label+str(n)] = float(np.mean(values<=n))
        summaries[m] = stats
    return seed,dict(ledger=ledger,history=digest.hexdigest(),summary=summaries)


def main() -> None:
    with ProcessPoolExecutor(max_workers=2) as pool:
        records = dict(pool.map(run,SEEDS))
    keys = records[SEEDS.start]["summary"]["dynamic"]
    means = {m:{k:float(np.mean([v["summary"][m][k] for v in records.values()]))
                for k in keys} for m in MODES}
    diff = {k:paired([v["summary"]["dynamic"][k]-v["summary"]["cold"][k]
                     for v in records.values()]) for k in keys}
    paths = [ROOT/"analysis/shoal_scale_common_plan.md",Path(__file__),
             ROOT/"mqr/studies/shoal_scale.py",ROOT/"experiments/shoal_scale_verify.py"]
    hashes = {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths}
    out = dict(inputs=hashes,means=means,diff=diff,rows=records)
    print(means)
    OUT.with_name("shoal_scale_common.json").write_text(json.dumps(out,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()

