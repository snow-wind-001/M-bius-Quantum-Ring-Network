"""Go22. Causal, finite-budget functional growth and long history interference."""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.go17_growth import restore, save
from mqr.studies.go22_arena import play, verify as verify_arena
from mqr.studies.go22_control import TARGETS, Lesson, grade, passed, referee, transaction
from mqr.studies.go22_ring import ARMS, LINK, UNPROTECTED, Guard, Student, View, observe, update
from mqr.studies.go22_stream import make_batch, verify


SEEDS = tuple(range(10201, 10232, 2))
DELAYS = (0, 16, 64, 127)
OUT = ROOT / "analysis/results/go22"
CACHE = ROOT / "checkpoints/go22"


def prepare(seed: int, audit: bool = True, *, reverse: bool = False, hybrid: bool = False) -> dict:
    if reverse and hybrid:
        raise ValueError("Choose one feedback rule")
    generator = torch.Generator().manual_seed(seed)
    layouts = []
    counter = 0

    def sample(key: int, n: int, held: bool = False, *, opening: bool = False):
        nonlocal counter
        counter += 1
        mirrored = reverse or (hybrid and key == 2)
        targets = TARGETS[key % 2 if mirrored and not opening else key]
        moves = make_batch(seed * 1000 + counter, n, sealed=held, targets=targets)
        if audit:
            layouts.extend(verify(moves, targets, sealed=held)["layouts"])
        if opening:
            # Take one representative per layout, randomising both intervention signs.
            return moves[torch.arange(0, n, 4) + torch.randint(4, (n // 4,), generator=generator)].tolist()
        delay = torch.randint(16, (n // 4,), generator=generator).repeat_interleave(4)
        view = observe(moves, torch.full((n,), key), 0 if held else delay)
        teacher = opposing if mirrored else referee
        labels = torch.tensor([2 * teacher(row, key) - 1 for row in moves.tolist()], dtype=torch.float64)
        assert torch.equal(labels, labels[:4].repeat(n // 4))
        return Lesson(view, labels)

    order = "CDACBDBA" if seed % 4 == 1 else "DCBDACAB"
    prior = [Lesson.join([sample(k, 8) for k in (0, 1)]) for _ in range(8)]
    stream = []
    for name in order:
        key = "ABCD".index(name)
        stream.append(dict(windows=[sample(key, 16) for _ in range(4)],
                           panels=[sample(k, 16) for k in (key, key, 0, 1)]))
    sealed = [sample(k, 128, True) for k in range(4)]
    starts = sample(2, 16, opening=True) + sample(3, 16, True, opening=True)
    assert len(set(layouts)) == len(layouts)
    return dict(seed=seed, layouts=layouts, prior=prior, order=order, stream=stream, sealed=sealed,
                starts=starts, teach=[True] * 4 + [False] * 4, reverse=reverse, hybrid=hybrid)


def opposing(row: list[int], key: int) -> int:
    """Change only the public high bit to reverse the action on the same history."""
    return referee(row, key % 2) ^ (key // 2)


def hybrid_rule(row: list[int], key: int) -> int:
    return opposing(row, key) if key == 2 else referee(row, key)


def report(student: Student, tests: list[Lesson], delay: int = 0, *, cut: bool = False) -> dict:
    result = {}
    for name, exam in zip("ABCD", tests):
        v = exam.view
        item = Lesson(View(v.signs, v.ages + delay, v.keys), exam.labels)
        result[name] = grade(student, item, cut=cut)
    return result


def old_data(student: Student, prior: list[Lesson]) -> tuple[Guard, Lesson]:
    """Same fixed 16 anchors and 32 replay items for every arm with a correct prior."""
    old = Lesson.join(prior)
    # In each chronological block store one A and one B action, balancing signs.
    idx = [16*i + 8*k + (i % 4) for i in range(8) for k in range(2)]
    saved = old.select(idx)
    margin = student.evaluate(saved.view)[0] * saved.labels
    keep = margin > 0
    if not bool(keep.any()):
        raise RuntimeError("No correct prior action for protection")
    reference = Guard(saved.view.select(keep), saved.labels[keep], .35 * margin[keep])
    replay = old.select([16*i + 8*k + 4 + (i+j) % 4 for i in range(8) for k in range(2) for j in (0, 2)])
    return reference, replay


def train(arm: str, data: dict, *, balanced: bool = False, angle: float = LINK,
          projection: str = "current", polarity: bool = False,
          shared_memory: bool = False) -> tuple[dict, Student, Guard, Lesson]:
    started = time.perf_counter()
    model = Student(arm, link_angle=angle)
    if shared_memory and arm not in ("linked", "dynamic"):
        raise ValueError("Shared memory ablation requires an expandable readout")
    model.shared_memory = shared_memory
    if polarity:
        model.polarity = [1] * 4
    warm = []
    for batch in data["prior"]:
        warm.append(update(model, batch.view, batch.labels, None))
    guard, replay = old_data(model, data["prior"])
    if projection not in ("current", "initial", "output"):
        raise ValueError("Unknown anchor projection")
    if projection == "initial" and arm not in ("mixed", "guard"):
        raise ValueError("Initial gradients require a fixed parameter layout")
    guard = replace(guard, weight_by_link=balanced, readout_only=projection == "output",
                    initial_jacobian=model.evaluate(guard.view, jac=True)[1] if projection == "initial" else None)
    tests = data["sealed"]
    stages = [report(model, tests)]
    receipts = []
    archived = {}
    resident = [model.resident_bytes()]
    for phase in data["stream"]:
        for w, row in enumerate(phase["windows"]):
            start = len(receipts) % 8 * 4
            model, entry = transaction(model, row, guard, replay.select(slice(start, start+4)),
                                       phase["panels"] if w == 0 else None, archived)
            if arm not in UNPROTECTED:
                assert float(guard.slack(model).min()) >= -1e-8
            receipts.append(entry)
            stages.append(report(model, tests))
            resident.append(model.resident_bytes())
        if entry["key"] >= 2 and arm in ("pool", "dynamic", "linked"):
            archived[entry["key"]] = row.select(torch.arange(8))
    elapsed = time.perf_counter() - started
    # At test time force each learned route back to the base, without retraining.
    ablated = model.copy()
    ablated.routes = [0] * 4
    result = dict(seed=data["seed"], arm=arm, order=data["order"], stages=stages,
                  delays={str(d): report(model, tests, d) for d in DELAYS},
                  cut=report(model, tests, cut=True), disabled=report(ablated, tests),
                  receipts=receipts, warm=warm, floors=guard.floor.tolist(),
                  issued=model.issued, allocated=len(model.weights), routes=model.routes,
                  theta=model.theta.tolist(), parameters=model.vector().numel(),
                  resident=resident, seconds=elapsed)
    return result, model, guard, replay


def run_arena(saved: tuple, data: dict, live: bool) -> dict:
    source, bank, replay = saved
    student = source.copy()
    steps = []

    def predict(opening: list[int], key: int) -> int:
        obs = observe(torch.tensor([opening]), torch.tensor([key]))
        return int(student.evaluate(obs)[0][0] > 0)

    def learn(rows: list[tuple[list[int], int, int]]) -> bool:
        moves, keys, labels = zip(*rows)
        v = observe(torch.tensor(moves), torch.tensor(keys))
        y = torch.tensor(labels, dtype=torch.float64) * 2 - 1
        target = replay.select(slice(len(steps) % 8 * 4, len(steps) % 8 * 4 + 4))
        steps.append(update(student, v, y, bank, (target.view, target.labels)))
        return steps[-1]["accepted"]

    starts, teach = data["starts"], data["teach"]
    teacher = opposing if data.get("reverse", False) else referee
    if data.get("hybrid", False):
        teacher = hybrid_rule
    record = play(starts, teach, predict, teacher, learn if live else None)
    summary = verify_arena(record, starts, teach, teacher)
    assert student.version == source.version + record["final_version"]
    if student.arm not in UNPROTECTED:
        assert float(bank.slack(student).min()) >= -1e-8
    unique = {(g["opening"], d["key"]) for g in record["games"] for d in g["decisions"] if d["paid"]}
    summary["unique_feedback"] = len(unique)
    return dict(record=record, summary=summary, steps=steps)


def run(config: tuple) -> int:
    seed, stage, arms = config
    torch.set_num_threads(1)
    if stage in ("all", "train"):
        data = prepare(seed)
        save(CACHE / f"data-{seed}.pt", data)
        save(OUT / f"inputs-{seed}.json",
             {k: data[k] for k in ("seed", "order", "layouts", "starts", "teach")})
    else:
        data = restore(CACHE / f"data-{seed}.pt")
    for arm in arms:
        path = CACHE / f"{arm}-{seed}.pt"
        if stage in ("all", "train"):
            stats, model, guard, replay = train(arm, data)
            save(OUT / f"train-{arm}-{seed}.json", stats)
            save(path, (model, guard, replay))
            print(seed, arm, stats["routes"], [round(g["quartet"], 3)
                  for g in stats["stages"][-1].values()], flush=True)
        if stage in ("all", "arena"):
            state = restore(path)
            games = dict(seed=seed, arm=arm, live=run_arena(state, data, True), frozen=run_arena(state, data, False))
            save(OUT / f"games-{arm}-{seed}.json", games)
            print(seed, arm, "verified", games["live"]["summary"]["wins"],
                  games["frozen"]["summary"]["wins"], flush=True)
    return seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=("all", "train", "arena"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or len(args.arms) != len(set(args.arms)):
        parser.error("Duplicate output destinations")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, [(s, args.stage, args.arms) for s in args.seeds]))
