"""Post-hoc E18 matched clock forks at zero through four learned quantity words."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import random

import numpy as np

from experiments.sound_confirm import (
    COUNT, DATA, OUT as ARCHIVE, PLAIN, PRESSURE, SEEDS, Check, Exam, language, permute, run,
)
from experiments.sound_probe import ROOT, check, stage

OUT = DATA/'sound_curve.json'
PLAN = ROOT/'analysis/sound_curve.md'
LOCK = '5f1b182fd885a4b75f6023009862339cca498c05340e64a0e960a019c1af0f23'
CONDITIONS = ('plain_affine', 'plain_break', 'pressure_affine')


class Forks(Check):
    """Collect read-only snapshots. Original Check decides all offers and updates."""
    def __init__(self, semantic, features: dict):
        super().__init__(semantic, features, 'checked')
        self.snapshots = {}
        self.measure = None
        self.history = []

    def settle(self, correct: bool | None) -> str:
        event = super().settle(correct)
        if self.snapshots is not None and self.moves in (256, 384, 512, 640, 768):
            saved = self.snapshots
            self.snapshots = None
            snapshot = deepcopy(self)
            self.snapshots = saved
            saved[self.moves//128-2] = snapshot
        if self.measure is not None and self.moves%32 == 0:
            self.history.append((self.paid, self.measure()))
        return event


def tape(seed: int) -> list:
    """Take precisely the original draws 768 to 1279, even for an empty old course."""
    rng = random.Random(seed+360101)
    return [rng.random() < .06 for _ in range(1280)][768:]


def curve(student: Forks, seed: int, schedule: tuple, panel: Exam, address: int) -> dict:
    """Copies do not receive any ignored lesson, action, menu or earlier receipt."""
    p = deepcopy(student)
    check(p.snapshots is None and not p.pending and not p.history, 'snapshot isolation')
    tasks, orders, _ = schedule
    unseen = [q for batch in tasks[6:10] for q in batch]
    check(len(unseen) == 32 and all(q.key not in p.book for q in unseen), 'seen exam')
    check(not {q.key[2] for q in unseen} & {key[2] for key in p.book}, 'seen operator')
    before, clock = p.paid, p.moves
    applicable = int(p.formula is not None)
    noise = tape(seed)

    def examine(items: list) -> float:
        return float(np.mean([panel.rate(p, q) for q in items]))

    p.measure = lambda: examine(unseen)
    p.history.append((before, p.measure()))
    old = examine(tasks[0])
    parts = []
    for j in range(4):
        parts.append(stage(p, tasks[j+6], orders[j+6], noise[128*j:128*(j+1)],
                           seed, (j+6)*128, panel))
    p.measure = None
    check(len(p.history) == 17 and p.moves-clock == 512 and p.paid-before ==
          sum(q['new'] for q in parts), 'billed exposure')
    first = next((paid-before for paid, value in p.history if value >= .8), None)
    return dict(start=p.history[0][1], end=p.history[-1][1], addressed=address,
                old_terms=before-address, prefix=before, new=p.paid-before, total=p.paid,
                action=float(np.mean([q['outcome'] for q in parts])),
                first_action=parts[0]['outcome'], n80=513 if first is None else first,
                missed=int(first is None), old0=old, old_end=examine(tasks[0]), law=applicable,
                mistakes=sum(q['wrong'] for q in parts),
                by_term=[[q['hits'].count('1'), q['new']] for q in parts],
                accuracy=[round(num, 10) for _, num in p.history],
                paid=[cost-before for cost, _ in p.history],
                matches=[q['trajectory'] for q in parts],
                margins=[g[0] for q in parts for g in q['games']])


def stream(job: tuple) -> tuple:
    seed, condition, expected, counts = job
    style, domain = condition.split('_')
    phrases = PLAIN if style == 'plain' else PRESSURE
    plan = permute(seed, domain, phrases)
    lang, panel = language(), Exam(seed)
    recorder = Forks(lang.__getitem__, counts)
    original = run(seed, domain, 'oracle', counts, lang, panel, recorder, schedule=plan)
    check(original['trace'] == expected['trace'], 'archived trajectory')
    address = recorder.snapshots[0].paid
    rows = [curve(recorder.snapshots[h], seed, plan, panel, address) for h in range(5)]
    end = rows[-1]
    check(end['by_term'] == expected['by_stage'][6:10] and end['start'] == expected['initial']
          and end['action'] == expected['online'] and end['new'] == expected['paid']
          and end['margins'] == original['games'][24:40], 'four-word endpoint')
    check(all(r['prefix'] == sum(s['cost'] for s in original['stages'][:2+h])
              for h, r in enumerate(rows)), 'old lesson charges')
    return condition, seed, rows


def summarize(data: dict) -> dict:
    n = len(data)
    w = np.random.default_rng(18587).multinomial(n, np.full(n, 1./n), size=10000)/n
    out = {}
    for key in ('start', 'end', 'action', 'first_action', 'addressed', 'old_terms',
                'prefix', 'new', 'total', 'n80', 'missed', 'old0', 'old_end', 'law', 'mistakes'):
        x = np.array([[r[key] for r in group] for group in data.values()])
        contrasts = {}
        for h, base in [(j, 0) for j in range(1, 5)]+[(j, j-1) for j in range(2, 5)]:
            delta = x[:, h]-x[:, base]
            contrasts[f'{h}-{base}'] = [float(delta.mean()), *np.quantile(
                w @ delta, [.025, .975]).tolist()]
        out[key] = dict(mean=x.mean(0).tolist(), sum=x.sum(0).tolist(), paired=contrasts)
    return out


def main() -> None:
    pre = PLAN.read_bytes().split(b'<!-- curve-results -->')[0]
    check(sha256(pre).hexdigest() == LOCK, 'description digest')
    old = json.loads(ARCHIVE.read_text())
    counts = json.loads(COUNT.read_text())['values']
    digest = sha256(COUNT.read_bytes()).hexdigest()
    check(old['features'] == digest, 'quantity feature digest')
    report = dict(source=sha256(ARCHIVE.read_bytes()).hexdigest(), design=LOCK,
                  features=digest, users=len(SEEDS), bootstrap=10000)
    rows = {condition: {} for condition in CONDITIONS}
    jobs = [(s, c, old[c][str(s)]['checked'], counts) for c in CONDITIONS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for c, s, trials in pool.map(stream, jobs):
            rows[c][s] = trials
            if s%8 == 0:
                print(c, s, flush=True)
    for c in CONDITIONS:
        report[c] = summarize(rows[c])
    report['streams'] = rows
    OUT.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
