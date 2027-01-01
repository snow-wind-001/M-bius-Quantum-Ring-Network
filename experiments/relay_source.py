"""E6 source-gated writing, using only paid outcomes to choose a tag."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.bridge_minicpm import sha256
from experiments.relay_online import CACHE, OUT, QUESTIONS, ROOT, load_inputs
from mqr.studies.bridge_board import Drill, labels
from mqr.studies.relay_student import Learner, Query, design, phase_states

PLAN = ROOT / 'analysis/relay_source_plan.md'
LOCK = 'ec4e27c71746eb71d2bed43dccbaad2b033739fd02600930e46919f9d1db5bea'
SEEDS = range(6801, 6833)
TAGS = (1, 2, 3, 4)
FIRST, ALL = -1, 0


def grouped(rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly order four layouts and their four action orders within each layout."""
    group = np.unique(np.sort(rows, axis=1), axis=0, return_inverse=True)[1]
    indices = np.concatenate([rng.permutation(np.flatnonzero(group == g))
                              for g in rng.permutation(4)])
    return rows[indices]


def schedules(rng: np.random.Generator, count: int, windows: int) -> list[np.ndarray]:
    """Return [16,segment] tags for each window. Balance all sources at each position."""
    if count not in (4, 8) or (4*windows) % count:
        raise ValueError('Expected complete source rotations')
    bank = []
    for _ in range(4*windows//count):
        tags = rng.permutation(np.arange(1, count+1))
        bank.extend(np.roll(tags, i) for i in rng.permutation(count))
    return list(np.repeat(np.stack(bank), 4, axis=0).reshape(windows, 16, count))


def observe(moves: np.ndarray, tags: np.ndarray, event: np.ndarray) -> dict:
    """States for [16,segment,4] events. Only an observed tag or position gates a write."""
    rows = np.arange(len(tags))[:, None]
    ordered = moves[rows, tags-1].reshape(len(tags), -1)
    writes = event[np.arange(ordered.shape[1]) % 2, ordered]
    states = phase_states(writes, (0, 4))
    bank = {FIRST: states[4], ALL: states[0]}
    visible = np.repeat(tags, 4, axis=1)
    for tag in TAGS:
        bank[tag] = phase_states(writes*(visible == tag)[..., None], (0,))[0]
    return bank


def predict(model: Learner, states: dict, query: Query, *, swap: bool = False) -> np.ndarray:
    gate = model.search.selected
    if swap:
        gate = gate % 4 + 1
    return np.where(model.score(design(states[gate]), query) >= 0, 1, -1)


def students(width: int, target: int) -> dict:
    """The target tag is used only by the known-source reference."""
    out = {}
    for name, keys in [('learn', TAGS), ('first', (FIRST,)), ('all', (ALL,)), ('known', (target,))]:
        model = Learner(width, gates=keys, knowledge='plain', guard=False, shared=.25)
        if len(keys) == 1:
            model.search.probes.clear()
            model.search.peak = 0
        out[name] = model
    return out


def run(seed: int, event: np.ndarray, prompts: dict) -> dict:
    target, rule = 1+(seed-6801) % 4, 2*(((seed-6801)//4) % 2)
    query = prompts['cue'][0][rule]
    drill, rng = Drill(seed), np.random.default_rng([seed, 967])
    models = students(event.shape[-1], target)
    train = {k: dict(hits=[], chosen=[], read_s=0., update_s=0.) for k in models}
    audit = {}
    state_s = 0.
    for split, n in [('teach', 4), ('four', 4), ('eight', 8)]:
        cases = dict(models, swap=models['learn'])
        by_pos = {k: np.zeros(n, dtype=int) for k in cases}
        positive, total = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        for tags in schedules(rng, n, 8):
            moves = np.stack([grouped(drill.draw(), rng) for _ in range(n)], axis=1)
            t = perf_counter()
            states = observe(moves, tags, event)
            state_s += perf_counter()-t
            if split == 'teach':
                guesses = {}
                for key, model in models.items():
                    train[key]['chosen'].append(model.search.selected)
                    t = perf_counter()
                    guesses[key] = predict(model, states, query)
                    train[key]['read_s'] += perf_counter()-t
                for key, model in models.items():
                    committed = guesses[key]
                    rewards = drill.act(moves[:, target-1], committed, rule)
                    train[key]['hits'].append(int(rewards.sum()))
                    t = perf_counter()
                    model.learn(states, query, np.where(rewards, committed, -committed))
                    train[key]['update_s'] += perf_counter()-t
            else:
                guesses = {key: predict(model, states, query, swap=(key == 'swap'))
                           for key, model in cases.items()}
                pos = (tags == target).argmax(1)
                truth = labels(moves[:, target-1], rule)
                total += np.bincount(pos, minlength=n)
                positive += np.bincount(pos[truth > 0], minlength=n)
                for key, guess in guesses.items():
                    by_pos[key] += np.bincount(pos[guess == truth], minlength=n)
        if split != 'teach':
            if not np.all(total == 128//n) or not np.array_equal(total, 2*positive):
                raise RuntimeError('Position or label imbalance')
            audit[split] = {k: v.tolist() for k, v in by_pos.items()}
        else:
            for key, model in models.items():
                train[key].update(gate=model.search.selected, risk=model.search.risk,
                                  steps=[v['step'] for v in model.log], cost=model.cost())
    return dict(seed=seed, target=target, axis=rule//2, train=train, terminal=audit,
                state_s=state_s)


def interval(delta: np.ndarray) -> list[float]:
    """Within eight source-axis strata, resample the four independent family seeds."""
    rng = np.random.default_rng(6845)
    sampled = delta.reshape(4, 8)[rng.integers(4, size=(10000, 4, 8)), np.arange(8)]
    return [float(delta.mean()), *np.quantile(sampled.mean((1, 2)), [.025, .975]).tolist()]


def summarize(rows: list[dict]) -> dict:
    train = {}
    for name in rows[0]['train']:
        traces = [r['train'][name] for r in rows]
        train[name] = dict(online=float(np.mean([t['hits'] for t in traces])/16),
                           read_us=float(np.mean([t['read_s'] for t in traces])*1e6/128),
                           update_us=float(np.mean([t['update_s'] for t in traces])*1e6/8),
                           steps=float(np.mean([t['steps'] for t in traces])),
                           cost=traces[0]['cost'])
    terminal = {}
    for group in ('four', 'eight'):
        e = {k: np.array([r['terminal'][group][k] for r in rows])
             for k in rows[0]['terminal'][group]}
        scores = {k: v.sum(1)/128 for k, v in e.items()}
        terminal[group] = {k: dict(acc=float(scores[k].mean()),
                                   position=(v.mean(0)*v.shape[1]/128).tolist(),
                                   learned_minus=interval(scores['learn']-scores[k]))
                           for k, v in e.items()}
    return dict(selected=sum(r['train']['learn']['gate'] == r['target'] for r in rows),
                train=train, terminal=terminal,
                state_us_per_case=float(np.mean([r['state_s'] for r in rows])*1e6/384))


def main() -> None:
    if sha256(PLAN) != LOCK:
        raise RuntimeError('Protocol changed')
    event, prompts = load_inputs()
    start = perf_counter()
    rows = [run(seed, event, prompts) for seed in SEEDS]
    report = dict(rows=rows, summary=summarize(rows), seconds=perf_counter()-start,
                  hashes={str(p.relative_to(ROOT)): sha256(p) for p in
                          (PLAN, Path(__file__).resolve(), CACHE, QUESTIONS,
                           ROOT/'mqr/studies/relay_student.py', ROOT/'mqr/studies/bridge_board.py',
                           ROOT/'experiments/relay_online.py')})
    (OUT/'relay_source.json').write_text(json.dumps(report, allow_nan=False)+'\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
