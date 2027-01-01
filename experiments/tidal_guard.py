"""Unannounced switches between natural commands and private mappings."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from analysis.tidal_score import interval
from experiments.tidal_stream import KEYS, inherit, prefix, pair, menu, closest, load, expand, CACHE
from mqr.studies.tidal_arrivals import PACK
from mqr.studies.tidal_guard import Candidate, MODES
from mqr.studies.tidal_new import RESERVE
from mqr.studies.tidal_semantic import Semantic, KEY, MAP
from mqr.studies.tidal_words import BLIND, ROOT, OUT

FILE = OUT/'tidal_guard.json'
ARMS = MODES + ('fresh_guard', 'fresh_ledger', 'fresh_write')


def generate(seed: int) -> tuple:
    r = random.Random(seed)
    candidates = {KEYS[w]: i for i, group in enumerate(PACK) for w in group}
    words = r.sample(sorted(candidates), len(candidates))
    codes = r.sample(sorted(KEY[w] for group in RESERVE for w in group), 16)
    teacher = candidates.copy()
    teacher.update({w: r.randrange(4) for w in codes})
    arrived = words[:16] + codes + words[16:32]
    return teacher, arrived, words[32:]


def trial(seed: int, start: Semantic, name: str) -> dict:
    tic = perf_counter()
    truth, arrived, held = generate(seed)
    s = Candidate(start, name.removeprefix('fresh_'))
    old = {KEY[w]: i for i, group in enumerate(BLIND) for w in group}

    def grade() -> list:
        def exact(answers, keys):
            return sum(int(np.array_equal(s.scores[k]>0, MAP[answers[k]])) for k in keys)
        return [exact(old, old), exact(truth, held)]
    paper, logs = [grade()], []
    for j in range(6):
        r = random.Random(3054100+seed*10+j)
        b = prefix(r)
        events = []
        for k in arrived[8*j:8*j+8]:
            initial = r.randrange(2)
            for a in (initial, 1-initial):
                options, votes, _ = pair(b, r)
                choice, _ = s.predict(a, (k,), votes)
                hist = b.move_history.copy()
                b.play(options[choice])
                white = menu(b, r, 1)[0]
                b.play(white)
                hit = choice == closest(hist, options, int(MAP[truth[k], a]))
                s.result(hit)
                events.append([k, a, *options, choice, white, int(hit)])
        b.play(100)
        b.play(100)
        assert b.game_over
        s.update()
        assert len(s.known)==len(start.known)+16*(j+1)
        assert all(int(s.scores[k]>0)==v for k, v in s.known.items())
        logs.append(dict(events=events, prefix=b.move_history[:32], decision=s.decisions[-1]))
        paper.append(grade())
    return dict(seed=seed, known=len(s.known), games=logs, exam=paper, seconds=perf_counter()-tic)


def summarize(runs: dict) -> tuple:
    metrics, extra = {}, {}
    for arm, students in runs.items():
        x = np.array([r['exam'] for r in students])/32
        hits = np.array([[[e[-1] for e in g['events']] for g in r['games']] for r in students])
        shifts = np.array([[g['decision']['step'] for g in r['games']] for r in students])
        metrics[arm] = dict(old_drop=x[:, 0, 0]-x[:, :, 0].min(1), old=x[:, -1, 0],
                            unseen=x[:, -1, 1], online=hits.mean((1, 2)), before=hits[:, :2].mean((1, 2)),
                            private=hits[:, 2:4].mean((1, 2)), after=hits[:, 4:].mean((1, 2)),
                            step=shifts.mean(1), moved=(shifts>1.e-10).sum(1))
        extra[arm] = dict(mean=x.mean(0).tolist(), active=(shifts>1.e-10).sum(0).tolist(),
                          mean_seconds=np.mean([r['seconds'] for r in students]))
    summary = {a: {k: interval(v) for k, v in d.items()} for a, d in metrics.items()}
    gaps = {}
    for arm in metrics:
        ref = 'fresh_guard' if arm.startswith('fresh') else 'guard'
        gaps[arm] = {k: interval(metrics[ref][k]-v) for k, v in metrics[arm].items()}
        print(arm, {k: round(v[0], 4) for k, v in summary[arm].items()}, extra[arm]['active'])
    return summary, gaps, extra


def main() -> None:
    data = OUT/'tidal_maps.json'
    old = json.loads(data.read_bytes())['record']
    with np.load(CACHE, allow_pickle=False) as d:
        bank = expand(d)
    f = load()
    runs = {m: [] for m in ARMS}
    for seed in range(30541, 30573):
        prior = inherit(f, 'inject', seed-140, old)
        prior.x, prior.prior = bank
        prior.evaluate()
        fresh = Semantic(bank, 'inject')
        for arm in ARMS:
            runs[arm].append(trial(seed, fresh if arm.startswith('fresh') else prior, arm))
    summary, gaps, extra = summarize(runs)
    paths = [data, CACHE, ROOT/'analysis/tidal_guard_plan.md', ROOT/'mqr/studies/tidal_guard.py',
             ROOT/'experiments/tidal_stream.py', Path(__file__).resolve()]
    result = dict(summary=summary, paired=gaps, extra=extra, records=runs,
                  inputs={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths})
    if FILE.exists():
        prev = json.loads(FILE.read_bytes())
        for d in (prev, result):
            for k, v in d['records'].items():
                d['extra'][k].pop('mean_seconds')
                for item in v:
                    item.pop('seconds')
        assert prev==result
    else:
        FILE.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
