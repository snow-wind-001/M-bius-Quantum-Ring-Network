"""E18. First encounter with a new quantitative modifier on a natural Go trajectory."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from experiments.sound_play import DATA, ROOT, REQUESTS, WORDS, Exam, Trial, language, menu
from mqr.go import GoBoard
from mqr.studies.keel_agent import Offer
from mqr.studies.sound_agent import Navigator


PHRASES = (
    "an empty basket", "a single candle", "a pair of gloves", "a trio of singers",
    "a quartet of musicians", "five silver coins", "half a dozen eggs", "seven days in a week",
)
SEEDS = tuple(range(18401, 18433))
MODES = ("oracle", "original", "table_stop", "table", "hint", "isolated")
DOMAINS = ("affine", "random", "break")
OUTPUT = DATA / "sound_novel.json"
PLAN = ROOT / "analysis/sound_novel_plan.md"


def infer(pairs: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Infer only a unique modular affine map consistent with four distinct inputs."""
    if len({x for x, _ in pairs}) < 4:
        return None
    fits = [(a, b) for a in (1, 3, 5, 7) for b in range(8)
            if all((a * x + b) % 8 == y for x, y in pairs)]
    return fits[0] if len(fits) == 1 else None


class Quantitative(Navigator):
    """Count features arrive as phrase-keyed observations, never as shift labels."""

    def __init__(self, semantic, variant: str, features: dict[str, int]):
        if variant not in MODES:
            raise ValueError("unknown variant")
        super().__init__(semantic, "isolated" if variant == "isolated" else "shared")
        self.variant = variant
        self.features = dict(features) if variant in ("original", "oracle", "hint") else {}
        self.confirmed = {}
        self.formula = None
        self.skipped = 0

    def _register(self, item: tuple, code: int) -> None:
        super()._register(item, code)
        # Every exact entry is produced by Navigator.settle on a paid local seal.
        votes = {}
        for (root, word), lag in self.exact.items():
            if word and root in self.address:
                votes.setdefault(word, []).append((lag - self.address[root]) % self.width)
        self.confirmed = {word: shifts[0] for word, shifts in votes.items()
                          if len(shifts) >= 2 and len(set(shifts)) == 1}
        self.formula = infer([(self.features[word], shift) for word, shift in self.confirmed.items()
                              if word in self.features])

    def components(self, item: tuple) -> tuple:
        lag, side = super().components(item)
        _, root, word = item
        if lag is None and root in self.address and word in self.features and self.formula is not None:
            a, b = self.formula
            lag = (self.address[root] + a * self.features[word] + b) % self.width
        return lag, side

    def offer(self, text: str, root: str, mod: str, pair: tuple[int, int]) -> Offer:
        proposal = super().offer(text, root, mod, pair)
        key, picks, choice, buy = self.pending
        row = self.book[key]
        if (buy and mod and self.variant in ("oracle", "original", "table_stop")
                and len(self.confirmed) >= 4 and row.hint is not None
                and self.hint(key) == row.hint and row.paid >= 3
                and row.wins[row.hint] == row.paid):
            self.pending = key, picks, choice, False
            self.skipped += 1
            return Offer(choice, False, "verified_hint", proposal.candidates)
        return proposal


def course(seed: int, domain: str) -> tuple:
    """Only the teacher has access to the private law and lag assignments."""
    if domain not in DOMAINS:
        raise ValueError("unknown domain")
    rng = random.Random(seed + 730001)
    roots = rng.sample(range(8), 8)
    a, b = rng.choice((1, 3, 5, 7)), rng.randrange(8)
    independent = [rng.randrange(8) for _ in range(8)]
    shifts = [(a * x + b) % 8 if domain == "affine" or (domain == "break" and x < 4)
              else independent[x] for x in range(8)]
    texts = rng.sample([s for pair in REQUESTS[:4] for s in pair], 8)
    sign = {s: i for pair in REQUESTS[:4] for i, s in enumerate(pair)}

    def group(offset: int, x: int | None = None) -> list[Trial]:
        word = "" if x is None else PHRASES[x]
        delta = 0 if x is None else shifts[x]
        return [Trial((texts[(i + offset) % 8], root, word),
                      (roots[i] + delta) % 8, sign[texts[(i + offset) % 8]])
                for i, root in enumerate(WORDS)]

    stages = [group(0), group(1), *[group(x + 2, x) for x in range(8)],
              group(0), group(5, 1)]
    orders = [[j for _ in range(16) for j in rng.sample(range(8), 8)] for _ in stages]
    return stages, orders, (a, b)


def run(seed: int, domain: str, variant: str, features: dict, lang: dict, exam: Exam,
        pupil: Quantitative | None = None, *, schedule: tuple | None = None) -> dict:
    if pupil is None:
        pupil = Quantitative(lang.__getitem__, variant, features)
    stages, orders, teacher_formula = course(seed, domain) if schedule is None else schedule
    noise = random.Random(seed + 360101)
    tape = sha256()
    results, old, games, held, formulas = [], [], [], [], []
    n, noisy = 0, 0

    def rate(tasks):
        return np.array([exam.rate(pupil, t) for t in tasks])

    for index, (tasks, order) in enumerate(zip(stages, orders)):
        if index == 6:
            held = [float(rate(s).mean()) for s in stages[6:10]]
        entry = rate(tasks)
        formulas.append(pupil.formula)
        initial = pupil.paid
        skips = pupil.skipped
        cost = [0] * 8
        n80 = [0 if x >= .8 else None for x in entry]
        hits, buys = [], []
        for j in order:
            task = tasks[j]
            if n % 32 == 0:
                board = GoBoard(10)
                pupil.clear_board()
                for i in range(8):
                    start = menu(board, random.Random(seed * 1000000 + n * 200 + i), 1)[0]
                    board.play(start)
                    pupil.observe(start)
            offset = seed * 1000000 + n * 200 + 60
            pair = tuple(menu(board, random.Random(offset), 2))
            offer = pupil.offer(*task.key, pair)
            correct = offer.choice == task.action(board.move_history, pair)
            black = pair[offer.choice]
            board.play(black)
            white = menu(board, random.Random(offset + 1), 1)[0]
            board.play(white)
            pupil.observe(black)
            pupil.observe(white)
            flipped = noise.random() < .06
            pupil.settle(bool(correct ^ flipped) if offer.buy else None)
            noisy += int(offer.buy and flipped)
            hits.append(int(correct))
            buys.append(int(offer.buy))
            cost[j] += int(offer.buy)
            tape.update(bytes([*pair, black, white, int(correct), int(offer.buy), int(flipped)]))
            n += 1
            if n % 32 == 0:
                board.play(100)
                board.play(100)
                if not board.game_over or len(board.move_history) != 74:
                    raise AssertionError("incomplete game")
                games.append(board.score()["margin_black"])
                for k, value in enumerate(rate(tasks)):
                    if value >= .8 and n80[k] is None:
                        n80[k] = cost[k]
        if sum(buys) != pupil.paid - initial:
            raise AssertionError("purchase mismatch")
        old.append(float(rate(stages[0]).mean()))
        results.append({
            "entry": float(entry.mean()), "exit": float(rate(tasks).mean()), "cost": sum(cost),
            "hits": sum(hits), "first_hits": sum(hits[:8]), "n80": n80, "skips": pupil.skipped - skips,
            "sealed": sum(pupil.book[t.key].saved is not None for t in tasks),
            "buys": "".join(map(str, buys)), "correct": "".join(map(str, hits)),
        })
    if pupil.pending or pupil.paid != sum(s["cost"] for s in results) or pupil.moves != n:
        raise AssertionError("inconsistent settlement")
    return {"games": games, "stages": results, "paid": pupil.paid, "flips": noisy,
            "old": old, "joint_entry": held, "formula_at_entry": formulas[6],
            "law_match": formulas[6] == teacher_formula if domain != "random" else None,
            "confirmed": len(pupil.confirmed), "conflicts": pupil.conflicts,
            "trace": tape.hexdigest()}


def inputs() -> tuple[dict, dict]:
    expected = dict(zip(PHRASES, range(8)))
    main = json.loads((DATA / "sound_count.json").read_text())["values"]
    follow = json.loads((DATA / "sound_count_follow.json").read_text())["values"]
    if follow != expected or set(main) != set(expected):
        raise ValueError("check the count features before interpreting the oracle")
    return main, follow


def stream(job: tuple[int, str]) -> tuple:
    seed, domain = job
    main, follow = inputs()
    lang, panel = language(), Exam(seed)
    trials = {name: run(seed, domain, name, main if name == "original" else follow, lang, panel)
              for name in MODES}
    if set(main.values()) == {1} and trials["original"]["trace"] != trials["table_stop"]["trace"]:
        raise AssertionError("constant count cue changed the table trajectory")
    return seed, domain, trials



def experiment(workers: int = 2) -> dict:
    start = perf_counter()
    records = {d: {} for d in DOMAINS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed, domain, trials in pool.map(stream, [(s, d) for d in DOMAINS for s in SEEDS]):
            records[domain][str(seed)] = trials
            if seed % 4 == 0:
                print(domain, seed, round(perf_counter() - start, 1), flush=True)
    report = {"plan": sha256(PLAN.read_bytes()).hexdigest(),
              "inputs": {file: sha256((DATA / file).read_bytes()).hexdigest() for file in
                         ("sound_count.json", "sound_count_follow.json")},
              "streams": records, "wall_seconds": perf_counter() - start}
    OUTPUT.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    experiment()
