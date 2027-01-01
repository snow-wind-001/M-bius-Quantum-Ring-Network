"""E28 hard lexical-confusion diagnostic on a fresh, deliberately enriched cohort."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from experiments.dune_revision import OUT, ROOT, PROGRAMS, Revision, curriculum, menu, prefix, signature, verdict
from mqr.studies.dune_revision import EDITS

ARMS = ("four", "two", "target", "adaptive")
SEEDS = range(28251, 28275)


class Monitor(Revision):
    """Charge votes in which the two confusable board metrics or tied lags differ."""

    def __init__(self, strategy: str):
        super().__init__()
        self.strategy = strategy

    def offer(self, stones: list[int], pair: tuple[int, int]) -> tuple[int, bool]:
        a, buy = super().offer(stones, pair)
        if not self.tracking or self.strategy == "four":
            return a, buy
        v = self.pending[0]
        metric, direction, depth = PROGRAMS[self.best]
        history = ((v >> (self.best & ~3)) & 15) not in (0, 15)
        rare = (metric in (1, 4) and a != ((v >> (8*(5-metric)+4*direction+depth)) & 1))
        if self.step == 1:
            self.general = 0
        if self.strategy == "two":
            interesting = history or not self.general
        else:
            interesting = history or rare or (metric not in (1,4) and not self.general)
        buy = self.purchases < 2 and (interesting or 17-self.step <= 2-self.purchases)
        if self.strategy == "adaptive" and not buy and self.purchases < 4:
            buy = any((self._key(r), y) in collection and a != ((v >> code) & 1)
                      for collection in (self.evidence, self.trials)
                      for r, y, code in EDITS[self.best])
        self.general += int(buy and not history)
        self.pending = (v, a, bool(buy))
        return a, bool(buy)


def run(args: tuple) -> tuple:
    seed, strategy = args
    q, stages, _, hold, meta = curriculum(seed)
    rng = random.Random(seed+91)
    a, b = rng.sample([1,4], 2)
    c = rng.choice([0,2,3,5])
    h = meta["h"]
    untouched = [j for j in hold if j//8 != a and j%4 != h]
    learner = Monitor(strategy)
    results = []
    for t, (lessons, _, _) in enumerate(stages[:8]):
        target = [j for j in hold if (j//8 == a if t<6 else j%4 == h)]
        def actual(i):
            if t == 6 and i%4 == h:
                return i + 3-2*h
            if i//8 == a and t in (3, 4):
                return i + 8*((b if t == 3 else c)-a)
            return i
        before = learner.count["paid"]
        hits = 0
        costs = []
        def panel():
            correct = sum(learner.infer(q[j])[0] == actual(j) for j in target)
            stable = sum(learner.infer(q[j])[0] == j for j in untouched)
            if not costs or costs[-1][1:] != [correct,stable]:
                costs.append([learner.count["paid"]-before,correct,stable])
        panel()
        for i, _, _ in lessons:
            goal = actual(i)
            charged = i+8*(b-a) if t<=1 and i//8 == a else goal
            learner.begin(q[i])
            registered = learner.tracking
            for _ in range(2):
                gen = random.Random(280000000+seed*500+learner.count["games"])
                board = prefix(gen)
                learner.open()
                for point in board.move_history:
                    learner.push(point)
                for _ in range(16):
                    pair = tuple(menu(board, gen, 2))
                    answer, pay = learner.offer(board.board.copy(), pair)
                    prior = board.copy()
                    board.play(pair[answer])
                    learner.push(pair[answer])
                    white = menu(board, gen, 1)[0]
                    board.play(white)
                    learner.push(white)
                    y = verdict(prior, pair, goal)[0]
                    z = verdict(prior, pair, charged)[0] if charged != goal else y
                    learner.settle(bool(answer == z) if pay else None)
                    if learner.last_edit:
                        panel()
                    hits += int(answer == y)
                board.play(100)
                board.play(100)
                assert board.game_over
                if registered:
                    n = learner.purchases
                    assert (n == 4 if strategy == "four" else 2 <= n <= 4 if strategy == "adaptive" else n == 2)
            learner.finish()
            if not registered:
                panel()
        panel()
        results.append(dict(paid=learner.count["paid"]-before, hits=hits, path=costs,
                            targets=len(target), stable=len(untouched)))
    assert learner.count["games"] == 384
    return seed, strategy, dict(p=results, cost=dict(learner.count), a=a, b=b, c=c, h=h)


def grade(obj):
    rows = obj["p"]
    stats = dict(total=sum(r["paid"] for r in rows), hit=sum(r["hits"] for r in rows)/6144,
                 forget=max(0.,rows[1]["path"][-1][2]/rows[1]["stable"]-
                    min(ok/r["stable"] for r in rows[2:] for _, _, ok in r["path"])))
    for t, r in enumerate(rows):
        stats[f"p{t}"] = int(r["path"][-1][1] == r["targets"])
        stats[f"paid{t}"] = r["paid"]
    stats["joint"] = stats["p2"]*stats["p3"]
    stats["overall"] = np.mean([stats[f"p{t}"] for t in range(2,8)])
    return stats


def main() -> None:
    stamp = signature()
    for p in (Path(__file__),ROOT/"analysis/dune_revision_focus_plan.md"):
        stamp[str(p.resolve().relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    data = {s: {} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for s, a, o in pool.map(run,[(s,a) for s in SEEDS for a in ARMS]):
            data[s][a] = o
    records = {a:[grade(d[a]) for d in data.values()] for a in ARMS}
    labels = list(records["four"][0])
    n = len(SEEDS)
    ids = np.random.default_rng(2825001).integers(n,size=(10000,n))
    w = np.array([np.bincount(x,minlength=n) for x in ids])/n
    def summary(x):
        return dict(zip(labels,np.vstack([x.mean(0), np.quantile(w@x,[.025,.975],axis=0)]).T.tolist()))
    m = {a:np.array([list(g.values()) for g in groups]) for a, groups in records.items()}
    out = dict(signature=stamp,rows=data,summary={a:summary(x) for a,x in m.items()},
               delta={a+"-"+b:summary(m[a]-m[b]) for a,b in (
                   ("target","two"),("adaptive","four"),("target","four"),("adaptive","target"))})
    (OUT/"dune_revision_focus.json").write_text(json.dumps(out,allow_nan=False,separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main()
