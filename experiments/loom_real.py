"""E32. Strict cross-day, disjoint-topic MovieLens 1M replay. Only aggregate outputs."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import resource
from time import perf_counter
import zipfile

import numpy as np

from analysis.loom_real_coverage import DAY, LOCK as COVER_LOCK, OUT as COVER, paths, windows
from experiments.arc_real import TITLES, paired
from experiments.harbor_natural import ARCHIVE, DATA, ROOT, embedding, source
from experiments.keel_ratings import CACHE
from experiments.sail_human import genre_mask
from mqr.studies.arc_real import require
from mqr.studies.loom_real import FilterSpec, Student, covariance, fit_blocks, metrics, predict, public_moments

PLAN = ROOT / "analysis/loom_real_plan.md"
LOCK = "f50baaa125cdb7e4cbd9ae33ac09f28f2d5ef7b1bf17b0807b7a4ac0dc97e252"
OUT = ROOT / "analysis/results/loom_real.json"


@dataclass(frozen=True)
class Cohort:
    old_items: np.ndarray
    old_bit: np.ndarray
    offers: np.ndarray
    ratings: np.ndarray
    quiz: np.ndarray
    truth: np.ndarray
    owner: np.ndarray
    side: np.ndarray
    gap: np.ndarray
    revisit: np.ndarray
    again: np.ndarray
    again_bit: np.ndarray

    @classmethod
    def make(cls, gates: list, domain: np.ndarray, n: int = 16, m: int = 8) -> tuple[Cohort, dict]:
        examples, returns, positions, ids, directions, later = [], [], [], [], [], []
        skips = 0
        for i, pair in enumerate(gates):
            for direction in (0, 1):
                row = paths(pair, direction, n, m, "new_both")
                if len(row) < 3:
                    continue
                old, support, quiz = row[:3]
                require(old[0, 3] > pair[2] and support[0, 3] - old[-1, 3] >= DAY
                        and quiz[0, 3] > support[-1, 3], "clock")
                require(np.all(domain[old[:, 1]] == direction)
                        and np.all(domain[np.r_[support[:, 1], quiz[:, 1]]] == 1 - direction),
                        "mixed themes")
                combined = np.concatenate(row)
                require(len(np.unique(combined[:, 0])) == 1
                        and len(np.unique(combined[:, 1])) == len(combined), "identity")
                if len(row) == 4:
                    require(row[3][0, 3] > quiz[-1, 3]
                            and np.all(domain[row[3][:, 1]] == direction), "return clock")
                    positions.append(len(examples))
                    returns.append(row[3])
                examples.append((old, support, quiz))
                ids.append(i)
                directions.append(direction)
                later.append(quiz[0, 3] - support[-1, 3])
                skips += int(pair[2] >= 0)
        old, support, quiz = (np.stack(rows) for rows in zip(*examples))
        later_block = np.stack(returns)
        _, owner, counts = np.unique(ids, return_inverse=True, return_counts=True)
        batch = cls(old[:, :, 1], (old[:, :, 2] >= 4).astype(float), support[:, :, 1], support[:, :, 2],
                    quiz[:, :, 1], quiz[:, :, 2], owner, np.array(directions),
                    support[:, 0, 3] - old[:, -1, 3], np.array(positions), later_block[:, :, 1],
                    (later_block[:, :, 2] >= 4).astype(float))
        info = dict(people=len(counts), both=int((counts == 2).sum()), paths=len(examples),
                    directions=np.bincount(directions).tolist(), used_prefix_skipped=skips,
                    return_paths=len(positions), return_people=len(np.unique(owner[positions])),
                    old_to_offer_s=np.quantile(batch.gap, [0, .25, .5, .75, 1]).tolist(),
                    support_to_exam_s=np.quantile(later, [0, .25, .5, .75, 1]).tolist(),
                    support_to_exam_24h=int(np.sum(np.array(later) >= DAY)))
        return batch, info


def prepare(with_extra: bool = False) -> tuple:
    require(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "plan")
    require(sha256(CACHE.read_bytes()).hexdigest() == TITLES, "title cache")
    coverage = json.loads(COVER.read_text())
    require(coverage["plan"] == COVER_LOCK, "preflight")
    records, genre = source()
    with zipfile.ZipFile(DATA) as handle:
        titles = handle.read("ml-1m/movies.dat").decode("latin1").splitlines()
    names = sorted({x for row in titles for x in row.split("::")[-1].split("|")})
    domain = genre_mask(genre, names)
    public, users, gates = windows(records, domain)
    batch, info = Cohort.make(gates, domain)
    info.update(known_people=int(np.unique(public[:, 0]).size), public_records=len(public),
                public_last=int(public[:, 3].max()), candidates=len(users),
                first_held=int(min(u[0, 3] for u in users)))
    require(info["public_last"] < info["first_held"], "global leakage")
    expected = coverage["coverage"]["new_both"]["16_8"]
    require(info["people"] == expected["unique"][2] and info["directions"] == expected["directions"]
            and info["return_people"] == expected["unique"][3], "preflight consistency")
    if with_extra:
        unused = [pair for pair in gates if all(len(paths(pair, j, 16, 8, "new_both")) < 3
                                                for j in (0, 1))]
        extra, extra_info = Cohort.make(unused, domain, 8, 4)
        require(extra_info["people"] + info["people"] == coverage["coverage"]["new_both"]["8_4"]["unique"][2],
                "nested cohorts")
        del unused
    del records, users, gates
    moments = public_moments(public, len(genre))
    count = np.bincount(public[:, 1], minlength=len(genre))
    collab = embedding(public, genre, moments.probabilities[:, 0], count)[:, -8:]
    with np.load(CACHE, allow_pickle=False) as f:
        q = f["title"]
    used = np.flatnonzero(np.linalg.norm(q, axis=1) > 0)
    shuffled = q.copy()
    shuffled[used] = q[np.random.default_rng(3201).permutation(used)]
    one = np.ones((len(q), 1))
    tables = dict(title=np.column_stack((one, q)), scalar=one,
                  permuted=np.column_stack((one, shuffled)), collab=np.column_stack((one, collab)))
    if with_extra:
        return batch, info, moments, tables, public, domain, extra, extra_info
    return batch, info, moments, tables


def play(model: FilterSpec, batch: Cohort, restart: bool = False, direct: bool = False,
         budget: int = 8) -> tuple[np.ndarray, np.ndarray, float, int]:
    """A causal sequence of prefixes. No access to unseen labels in forecasts."""
    n = len(batch.owner)
    student = Student(model, n, direct)
    if not restart:
        for j in range(16):
            student.pay(batch.old_items[:, j], batch.old_bit[:, j], True)
    frozen = student.read()[:, 0].copy()
    frozen.flags.writeable = False
    watched = batch.revisit
    old = batch.again
    def recalled(v: np.ndarray) -> np.ndarray:
        p = model.p[old, 0]
        z = np.einsum("nkd,nd->nk", model.x[old], v[watched])
        return 1 / (1 + np.exp(-(np.log(p) - np.log1p(-p) + z).clip(-32., 32.)))
    keep = recalled(frozen)
    quiz, latest = [], []
    for k in range(budget + 1):
        if k:
            student.pay(batch.offers[:, k - 1], batch.ratings[:, k - 1], False)
        state = student.read()
        quiz.append(predict(model, state, batch.quiz))
        latest.append(recalled(state[:, 0]))
    drift = float(np.max(np.abs(recalled(frozen) - keep)))
    size = student.matrix[0].nbytes + student.mean[0].nbytes + frozen[0].nbytes
    return np.stack(quiz, axis=1), np.stack(latest, axis=1), drift, int(size)


def per_user(x: np.ndarray, owners: np.ndarray) -> np.ndarray:
    """Use each person's mean across their available replay directions."""
    _, idx, counts = np.unique(owners, return_inverse=True, return_counts=True)
    out = np.zeros((len(counts), *x.shape[1:]))
    np.add.at(out, idx, x)
    return out / counts.reshape(-1, *([1] * (x.ndim - 1)))


def pairs(s: dict) -> dict:
    main = s["title"][:, 6]
    return dict(fresh6=main - s["fresh"][:, 6], full_fresh=main - s["fresh"][:, 8],
                full_title=main - s["title"][:, 8], scalar=main - s["scalar"][:, 6],
                collab=main - s["collab"][:, 6], permuted=main - s["permuted"][:, 6],
                diagonal=main - s["diagonal"][:, 6], open=s["title"][:, 0] - s["fresh"][:, 0])


def compare(scores: dict, owners: np.ndarray, seed: int) -> dict:
    diff = pairs(scores)
    statistics = paired({k: per_user(v, owners) for k, v in diff.items()}, seed)
    checks = [statistics[key][2] for key in ("fresh6", "full_fresh", "full_title")]
    return dict(people=len(np.unique(owners)), paths=len(owners), contrasts=statistics,
                pass_primary=checks[0] < 0 and max(checks[1:]) < .002,
                pass_title=max(statistics[k][2] for k in ("scalar", "collab", "permuted")) < 0)


def reach(x: np.ndarray, reference: np.ndarray) -> dict:
    use = (x[:, 0] < .8) & (reference[:, 0] < .8)
    achieved = (x[use] >= .8)
    seen = np.maximum.accumulate(achieved, axis=1)
    return dict(trials=len(x), already=int((x[:, 0] >= .8).sum()), common=int(use.sum()),
                attained=achieved.sum(0).tolist(), cumulative=seen.sum(0).tolist(),
                never=int((~seen[:, -1]).sum()))


def evaluate(batch: Cohort, specs: dict) -> tuple[dict, dict]:
    scores, timing, info, recalls = {}, {}, {}, {}
    swapped = {}
    for name in (*specs, "fresh", "direct", "diagonal_reset"):
        which = "title" if name in ("fresh", "direct") else "diagonal" if name == "diagonal_reset" else name
        tic = perf_counter()
        answer, later, drift, payload = play(specs[which], batch, name in ("fresh", "diagonal_reset"),
                                              direct=name == "direct")
        timing[name] = perf_counter() - tic
        if name in ("title", "diagonal"):
            swapped[name] = answer
        if name in ("direct", "diagonal_reset"):
            key = "title" if name == "direct" else "diagonal"
            start = 0 if key == "title" else 1
            distance = float(np.max(np.abs(answer[..., start:] - swapped[key][..., start:])))
            require(distance < 1.e-11, "direct or diagonal equivalence")
            info[name] = dict(max_difference=distance)
            continue
        scores[name] = metrics(answer, np.broadcast_to(batch.truth[:, None, :], answer.shape[:-1]))
        recalls[name] = np.square(later - batch.again_bit[:, None, :]).mean(-1)
        info[name] = dict(bytes=payload, sealed_drift=drift,
                          means={k: per_user(v, batch.owner).mean(0).tolist() for k, v in scores[name].items()},
                          revisit=per_user(recalls[name], batch.owner[batch.revisit]).mean(0).tolist())
    main = {k: v["fine"] for k, v in scores.items()}
    own = batch.owner
    both = np.bincount(own)[own] == 2
    selections = dict(all=np.ones(len(own), bool), source_A=batch.side == 0, source_B=batch.side == 1,
                      two_sides=both, week=batch.gap >= DAY * 7)
    comparisons = {k: compare({a: v[sel] for a, v in main.items()}, own[sel], 3202 + i)
                   for i, (k, sel) in enumerate(selections.items())}
    other = {}
    for i, metric in enumerate(("root", "joint", "exact", "fine_acc", "fine_nll")):
        contrasts = pairs({k: v[metric] for k, v in scores.items()})
        other[metric] = paired({k: per_user(v, own) for k, v in contrasts.items()}, 3210 + i)
    old = batch.owner[batch.revisit]
    h = recalls["title"]
    later = paired(dict(updated_minus_frozen=per_user(h[:, 6] - h[:, 0], old),
                        frozen_minus_public=per_user(h[:, 0] - recalls["fresh"][:, 0], old),
                        updated_minus_fresh=per_user(h[:, 6] - recalls["fresh"][:, 6], old)), 3215)
    reached = {metric: {k: reach(scores[k][metric], scores[ref][metric])
                        for k, ref in (("title", "fresh"), ("fresh", "title"))}
               for metric in ("exact", "fine_acc")}
    return dict(models=info, contrasts_fine=comparisons, diagnostics=other, old=later, reaches=reached), timing


def run() -> tuple[dict, dict]:
    started = perf_counter()
    batch, info, moments, tables = prepare()
    tic = perf_counter()
    specs, prior = {}, {}
    for name, x in tables.items():
        blocks, raw = fit_blocks(moments, x)
        prior[name] = dict(moments=raw.tolist(), psd=blocks.tolist())
        specs[name] = FilterSpec(x, moments.probabilities, covariance(blocks, x.shape[1]))
        if name == "title":
            specs["diagonal"] = FilterSpec(x, moments.probabilities, covariance(blocks, x.shape[1], True))
    fit_s = perf_counter() - tic
    scores, times = evaluate(batch, specs)
    result = dict(plan=LOCK, source=ARCHIVE, cache=TITLES, numpy=np.__version__, coverage=info,
                  priors=prior, **scores)
    return result, dict(fit_s=fit_s, arms_s=times, elapsed_s=perf_counter() - started,
                        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result, resources = run()
    if args.verify:
        saved = json.loads(OUT.read_text())
        saved.pop("resources")
        require(saved == result, "result fields")
    else:
        OUT.write_text(json.dumps(dict(result, resources=resources), indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(verified=args.verify, coverage=result["coverage"], resources=resources,
                          primary=result["contrasts_fine"]["all"]), indent=2))
