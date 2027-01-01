"""Independent ledger checks and paid-bit replay for the E28 revision student."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import dune_revision as run
from mqr.studies.dune_revision import PROGRAMS, Revision

OUT = ROOT/"analysis/results/dune_revision_verify.json"
BUDGETS = (0, 8, 16, 32, 64, 96, 128, 192)
SWITCH = (2, 3, 4, 5, 6, 7)


class Witness(Revision):
    """Passive shadow replay checking the inputs to the live student's commits."""

    def __init__(self, mode: str):
        super().__init__(mode)
        self.history = {}
        self.verified = []
        self.payments = 0
        self.lesson = 0
        self.columns = {}
        self.request = None
        self.tally = []
        self.external_archive = {}

    def begin(self, query):
        self.request = query
        super().begin(query)

    def settle(self, feedback):
        v, a, buy = self.pending
        assert (feedback is not None) == buy
        self.payments += int(buy)
        if self.tracking and buy:
            for key, trial in list(self.trials.items()):
                ((role, i), new) = key
                if i != self.current[role] or self.count["games"] <= trial.game:
                    continue
                p = list(PROGRAMS[self.best])
                p[role] = new
                alternative = PROGRAMS.index(tuple(p))
                if ((v >> alternative) & 1) == a:
                    continue
                if feedback:
                    self.history.pop(key, None)
                else:
                    self.history.setdefault(key, []).append((self.count["games"], self.current))
        super().settle(feedback)
        assert self.count["paid"] == self.payments
        self.history = {k: h for k, h in self.history.items() if k in self.trials}

    def _commit(self, role, label, code, trial):
        key = ((role, self.current[role]), label)
        evidence = self.history[key]
        assert len(evidence) == trial.wins >= 2
        assert all(g > trial.game for g, ids in evidence)
        assert any(ids != trial.origin for g, ids in evidence)
        current = self.current[role]
        old = self.labels.copy()
        before = self.best
        previous = self.external_archive.get(current)
        super()._commit(role, label, code, trial)
        self.external_archive[current] = old[current]
        assert self.last_edit[5] == int(previous == label)
        assert self.best == code != before
        assert {i for i in old if old[i] != self.labels[i]} == {current}
        assert self.labels[current] == label
        for (r, _), i in self.index.items():
            if i in self.labels:
                x = self.mem[r].scores(self.cues[i].vector[None])
                assert np.max(np.abs(x - np.eye(8)[self.labels[i]])) < 1.e-8
        self.verified.append([trial.game, self.count["games"], len(evidence)])

    def finish(self):
        super().finish()
        self.lesson += 1
        if self.lesson in self.columns:
            role, cue, target = self.columns[self.lesson]
            key = self.key(role, cue)
            self.tally.append([self.labels.get(self.index.get(key)), target])


def comparable(data: dict) -> dict:
    data = {k: v for k, v in data.items() if k not in ("panel_time", "elapsed")}
    data["phases"] = [{k: v for k, v in r.items() if k != "trace_s"} for r in data["phases"]]
    return data


def replay(args: tuple) -> dict:
    seed, primary, success = args
    query, phases, _, _, meta = run.curriculum(seed)
    watched = Witness("revision")
    for t, (_, selected, goal) in enumerate(phases):
        r = 2 if t in (6, 7) else 0
        i = selected[0]
        watched.columns[24*(t+1)+4*(t==8)] = (r, query[i][r], PROGRAMS[goal[i]][r])
    with patch.object(run, "Revision", return_value=watched):
        recovered = run.evaluate((seed, "revision", success))[-1]
    assert comparable(recovered) == comparable(primary)
    assert len(watched.verified) == len(primary["edits"])
    assert len(watched.tally) == 9
    return dict(locks=watched.tally, verified=len(watched.verified), games=watched.count["games"],
                poison=int(watched.tally[1][0] == meta["b"]),
                repair=int(watched.tally[2][0] == meta["a"]))


def times(obj: dict) -> tuple:
    """Use exact observed checkpoint times only, returning infinity on failure."""
    good = [n for n, ok, _ in obj["paths"] if 5*ok >= 4*obj["targets"]]
    last_bad = max((n for n, ok, _ in obj["paths"] if 5*ok < 4*obj["targets"]), default=-1)
    return min(good, default=np.inf), min((n for n in good if n > last_bad), default=np.inf)


def grade(row: dict) -> dict:
    ph, count, edits = row["phases"], row["count"], row["edits"]
    assert count["games"] == 440 and count["actions"] == 7040
    assert count["paid"] == sum(sum(p["ledger"]) for p in ph)
    assert count["paid"] == sum(count.get(k, 0) for k in ("initial", "watch", "validate"))
    assert count["paid"]-count.get("initial", 0) == 4*count.get("monitored", 0)
    assert count.get("wake", 0)+count.get("write", 0) == len(edits)
    assert row["drift"] <= 1.e-8
    base = ph[1]["paths"][-1][2] / ph[1]["stable"]
    out = dict(hit=sum(p["hit"] for p in ph)/7040, total=count["paid"],
               slots=count["slots"]/440, wall=row["elapsed"], aux=row["peak_aux"],
               payload=row["payload_peak_end"], trial_arrays=row["update_arrays"],
               end_bytes=ph[-1]["payload"], monitors=count.get("monitored", 0),
               first_fee=count.get("initial", 0), check=count.get("validate", 0),
               watch=count.get("watch", 0), edits=len(edits), step=row["path"],
               nominations=count.get("nominations", 0), veto=count.get("veto", 0),
               wake=count.get("wake", 0), paid_cold=sum(sum(p["ledger"]) for p in ph[:2]),
               old_start=base, f_old=max(0., base-min(k/p["stable"] for p in ph[2:]
                                                      for n, _, k in p["paths"])),
               old_end=ph[-1]["paths"][-1][2]/ph[-1]["stable"],
               burst_ok=ph[-1]["brief"][0]/ph[-1]["targets"],
               burst_clean=int(ph[-1]["brief"][0] == ph[-1]["targets"]))
    # Edit structure is stage, input, truth, bill, game, paid, role, old, new, wake, nomination ...
    out["false_writes"] = sum(PROGRAMS[e[8]][e[6]] != PROGRAMS[e[2]][e[6]] for e in edits)
    for t, p in enumerate(ph):
        assert len(p["ledger"]) == (28 if t == 8 else 24)
        total = sum(p["ledger"])
        assert total == p["count"].get("paid", 0)
        assert p["paths"][0][0] == 0
        assert all(0 <= n <= total for n, _, _ in p["paths"])
        assert all(x[0] < y[0] for x, y in zip(p["paths"], p["paths"][1:]))
        a, b = times(p)
        d = dict(end=int(np.isfinite(b)), hit=p["affected_hit"]/p["affected"],
                 paid=total, wake=sum(e[0]==t and e[9] for e in edits),
                 changes=sum(e[0]==t for e in edits), all_hit=p["hit"]/(len(p["ledger"])*32),
                 retained=p["paths"][-1][2]/p["stable"], locks=p["locks"],
                 end_score=p["paths"][-1][1]/p["targets"], transient=int(a != b))
        for i in BUDGETS:
            d[f"first{i}"] = int(a <= i)
            d[f"stable{i}"] = int(b <= i)
        out.update({f"p{t}_{k}": v for k, v in d.items()})
    for k in ("end", "hit", "paid", "transient", *[f"{g}{b}" for g in ("first","stable") for b in BUDGETS]):
        out[k] = np.mean([out[f"p{t}_{k}"] for t in SWITCH])
    out["third"] = out["p4_end"]
    out["back"] = np.mean([out[f"p{t}_end"] for t in (3, 5, 7)])
    return out


def validate() -> dict:
    raw = json.loads(run.TRIAL.read_bytes())
    assert raw["signature"] == run.signature()
    scores, ties = run.paper(seed=2816001)
    assert np.array_equal(scores, raw["scores"]) and np.array_equal(ties, raw["ties"])
    success = scores.min(2) >= .8
    rows = list(raw["rows"].values())
    assert len(rows) == 32 and tuple(map(int, raw["rows"])) == tuple(run.SEEDS)
    same = {a: 0 for a in run.ARMS}
    records = {a: [] for a in run.ARMS}
    for row in rows:
        assert row["revision"]["digest"] == row["direct"]["digest"]
        assert row["revision"]["edits"] == row["direct"]["edits"]
        for arm in run.ARMS:
            records[arm].append(grade(row[arm]))
            same[arm] += int(all(a["ledger"] == b["ledger"] for a,b in
                              zip(row["revision"]["phases"], row[arm]["phases"], strict=True)))
    with ProcessPoolExecutor(max_workers=3) as pool:
        logs = list(pool.map(replay, [(seed, row["revision"], success)
                                      for seed, row in zip(run.SEEDS,rows,strict=True)]))
    n = len(rows)
    draws = np.random.default_rng(28111).integers(n,size=(10000,n))
    w = np.array([np.bincount(i,minlength=n) for i in draws])/n
    fields = list(records["revision"][0])

    def summarize(x):
        vals = np.vstack([x.mean(0), np.quantile(w@x,[.025,.975],axis=0)])
        return dict(zip(fields,vals.T.tolist()))

    m = {a: np.array([[s[k] for k in fields] for s in rec]) for a,rec in records.items()}
    gains = {}
    for arm in run.ARMS[1:]:
        pairs = []
        for row in rows:
            valid = []
            for t in SWITCH:
                x, y = (times(row[a]["phases"][t])[1] for a in ("revision", arm))
                if np.isfinite(x) and 0 < y < np.inf:
                    valid.append((y-x)/y)
            pairs.append((len(valid), np.mean(valid) if valid else 0.))
        counts, avg = np.array(pairs).T
        den = w @ (counts > 0)
        sample = (w@avg)[den>0]/den[den>0]
        gains[arm] = dict(comparable=int(counts.sum()), students=int((counts>0).sum()),
                          stable=([float(np.mean(avg[counts>0])), *np.quantile(sample,[.025,.975]).tolist()]
                                  if len(sample) else None))
    return dict(sha256=sha256(run.TRIAL.read_bytes()).hexdigest(), verified=logs,
                paired_ledger=same, programs=int(success.sum()), simulations=n*len(run.ARMS)*440,
                summary={a: summarize(x) for a, x in m.items()},
                delta={a: summarize(m["revision"]-m[a]) for a in run.ARMS[1:]},
                stable_gain=gains)


if __name__ == "__main__":
    OUT.write_text(json.dumps(validate(), separators=(",", ":"), allow_nan=False)+"\n")
