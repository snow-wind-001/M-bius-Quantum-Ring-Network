"""Reconstruct exact program agreement and compare the prespecified 80% test."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.dune_revision import OUT, TRIAL, PROGRAMS, ARMS, curriculum, signature


def strict(row, stages, stable, success, local):
    """Start from 12 unique E27 locks with a deterministic biller, replay every later edit."""
    assert row["phases"][2]["locks"] == 12 and all(e[0] >= 2 for e in row["edits"])
    a, b = row["meta"]["a"], row["meta"]["b"]
    active = [i + 8*(b-a) if i//8 == a else i for i in range(48)]
    data = {}
    results = []
    for t in range(2,9):
        _, target, goal = stages[t]
        replay, exact = [], []
        previous = sum(p["count"].get("paid",0) for p in row["phases"][:t])
        def panel(n):
            for history, table in ((replay,success),(exact,np.eye(48,dtype=bool))):
                hit = sum(int(table[goal[i],active[i]]) for i in target)
                keep = sum(int(table[i,active[i]]) for i in stable)
                if not history or history[-1][1:] != [hit,keep]:
                    history.append([n,hit,keep])
        panel(0)
        for e in row["edits"]:
            if e[0] != t:
                continue
            _, i, true, _, game, paid, r, old, new = e[:9]
            assert old == active[i] and true == goal[i]
            for j,p in enumerate(PROGRAMS):
                if (j == i if local else p[r] == PROGRAMS[i][r]):
                    q = list(PROGRAMS[active[j]])
                    q[r] = PROGRAMS[new][r]
                    active[j] = PROGRAMS.index(tuple(q))
            panel(paid-previous)
        assert replay == row["phases"][t]["paths"]
        results.append(exact)
        data[f"p{t}"] = int(exact[-1][1] == len(target))
        data[f"role{t}"] = int(all(PROGRAMS[active[j]][2 if t in (6,7) else 0]
                    == PROGRAMS[goal[j]][2 if t in (6,7) else 0] for j in target))
    data["exact"] = np.mean([data[f"p{t}"] for t in range(2,8)])
    data["role"] = np.mean([data[f"role{t}"] for t in range(2,8)])
    data["old_loss"] = 1.-min(item[2]/len(stable) for trace in results for item in trace)
    return data


def main() -> None:
    obj = json.loads(TRIAL.read_bytes())
    assert signature() == obj["signature"]
    success = np.asarray(obj["scores"]).min(2) >= .8
    confusions = np.argwhere(success & ~np.eye(48,dtype=bool)).tolist()
    records = {}
    for seed, row in obj["rows"].items():
        _, phases, stable, _, _ = curriculum(int(seed))
        records[seed] = {a:strict(row[a], phases, stable, success, a=="local_edit") for a in ARMS}
    n = len(records)
    ids = np.random.default_rng(28111).integers(n,size=(10000,n))
    w = np.array([np.bincount(i,minlength=n) for i in ids])/n
    labs = list(next(iter(records.values()))["revision"])
    values = {a: np.array([list(r[a].values()) for r in records.values()]) for a in ARMS}
    def summarize(v):
        return dict(zip(labs,np.vstack([v.mean(0),np.quantile(w@v,[.025,.975],axis=0)]).T.tolist()))
    result = dict(sha256=sha256(TRIAL.read_bytes()).hexdigest(), confusions=confusions,
                  summary={a:summarize(x) for a,x in values.items()},
                  delta={a:summarize(values["revision"]-x) for a,x in values.items()},rows=records)
    (OUT/"dune_revision_exact.json").write_text(json.dumps(result, allow_nan=False,separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main()
