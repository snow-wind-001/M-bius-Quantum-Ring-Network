"""E23. Transfer on real trajectories, autonomous continuations to double pass."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import random
from time import perf_counter

import numpy as np

from experiments.fjord_engine_continue import AT, auto_move, field
from experiments.inlet_engine import (
    BUDGET, DATA, LOG, MARGINS, ROOT, SEEDS, Command, SayuriGTPClient, Student,
    bisectors, checked, closest, digest, discover_sayuri_paths, environment, margin, menu,
    opening, prior, target, task,
)
from experiments.inlet_engine_score import exceptions
from mqr.go import GoBoard

PLAN = ROOT / 'analysis/inlet_engine_full_plan.md'
LOCK = 'e5e423145edf843b2274cb37ee0890a4e084c1b2f010a83ce0d43efb75638158'
OUT = DATA / 'inlet_engine_full.json'
NAMES = ('graph', 'table', 'matched')


def future(seed: int) -> tuple:
    """Evaluator-only recipes. The new intervention is independent of the disclosed names."""
    r = random.Random(23700000+seed)
    seq = environment(seed)
    used = {(c.speaker, c.phrase) for c in seq}
    edges = [(u, w) for u in range(4) for w in range(4) if (u, w) not in used]
    checked(len(edges) == 1, 'wrong holdout size')
    for w in (4, 5):
        edges.append((r.choice([u for u in range(4) if (u, w) not in used]), w))
    r.shuffle(edges)
    exception = r.randrange(3)
    swap = {c.phrase: c.reverse for c in seq}
    # Read conventions exclusively as the simulation environment, never as model inputs.
    speakers = {c.speaker: c.orientations[0] ^ c.reverse for c in seq[:7]}
    commands = []
    for phase, (u, w) in enumerate(edges):
        bit = speakers[u] ^ swap[w] ^ int(phase == exception)
        commands.append(Command(u, w, swap[w], (bit,)))
    commands.append(seq[7+int(np.argmax(exceptions(seq)))])
    return commands, exception


def recover(seed: int, model: tuple, text: dict, raw: dict) -> tuple:
    """Rebuild each resident only from public inputs and that resident's own paid bits."""
    learners = {a: Student(a) for a in NAMES}
    costs = dict.fromkeys(NAMES, 0)
    for phase, c in enumerate(environment(seed)):
        for s in learners.values():
            s.begin(c.speaker, c.phrase, margin(c, text), phase < 7)
        for j in range(BUDGET):
            _, _, votes, slot = task(10000*seed + 100*phase + j, 9, model)
            matched = None
            for name, s in learners.items():
                rec = raw[name][phase]
                got, buy, which, _ = s.offer(votes, slot, matched if name == 'matched' else None)
                checked(got == rec['actions'][j] and buy == rec['paid'][j]
                        and which == rec['questions'][j], 'different historical action')
                if name == 'graph':
                    matched = buy
                s.settle(rec['verdicts'][j])
                costs[name] += int(buy)
        for name, s in learners.items():
            checked(abs(s.p-raw[name][phase]['p'][-1]) < 1.e-14, 'different posterior')
            s.finish()
    return learners, costs


def run_game(seed: int, index: int, c: Command, policy: Student, shadow: Student | None,
             model: tuple, raw: dict, judge, replay: list | None = None) -> dict:
    group = [policy] if shadow is None else [policy, shadow]
    old = []
    before = []
    for s in group:
        old.append({k: s.archive.read(k) for k in np.flatnonzero(s.archive.seen)})
        before.append(s.begin(c.speaker, c.phrase, margin(c, raw), False))
        checked(s.revisit == (index == 3), 'wrong novelty')
    b, d, _ = opening(235000000 + seed*10 + index, 0)
    visits = np.zeros(100, int)
    events = []
    while not b.game_over:
        turn = len(b.move_history)
        policy_field = field(b, d, model) if b.to_play == 1 else None
        if turn in AT:
            r = random.Random(241000000 + seed*100 + index*10 + AT.index(turn))
            pairs, slot = [menu(b, r, 2) for _ in range(9)], r.randrange(2)
            votes = (bisectors(np.asarray(pairs)) @ policy_field[2]).clip(0., 1.)
            commits = [policy.offer(votes, slot)]
            action, paid, probe, _ = commits[0]
            if shadow is not None:
                commits.append(shadow.offer(votes, slot, paid))
                checked(commits[1][1:3] == commits[0][1:3], 'unmatched signal')
            original = b.copy()
            chosen = pairs[0][action]
            b.play(chosen)
            d.push(chosen)
            # Both answers and the physical move precede this external query.
            ref = target(judge, original) if replay is None else replay[len(events)]['ref']
            checked(ref < 100 and original.is_legal(ref), 'invalid teacher point')
            side = slot ^ c.orientations[0]
            answer = closest([ref], pairs[0], 0) ^ side
            probe_answer = closest([ref], pairs[probe], 0) ^ side
            for s, decision in zip(group, commits):
                s.settle(bool(decision[3] == probe_answer) if paid else None)
            events.append(dict(pair=pairs[0], clarify=pairs[probe], slot=slot, commits=commits,
                               paid=paid, correct=[int(v[0] == answer) for v in commits], ref=ref))
        else:
            a = auto_move(b, visits, None if policy_field is None else policy_field[2])
            b.play(a)
            if a != 100:
                visits[a] += 1
                d.push(a)
        checked(len(b.move_history) < 425, 'visit accounting')
    checked(len(events) == len(AT) and b.move_history[-2:] == [100, 100], 'incomplete trajectory')
    drifts = []
    for s, frozen in zip(group, old):
        s.finish()
        drifts.append(max(abs(s.archive.read(k)-p) for k, p in frozen.items()))
    checked(max(drifts) < 1.e-12, 'old mapping changed')
    return dict(events=events, history=b.move_history, score=b.score()['margin_black'],
                begin=before, end=[s.p for s in group], drift=max(drifts))


def run_student(seed: int, old: dict, model: tuple, text: dict, judge, replay: list | None) -> dict:
    active, price = recover(seed, model, text, old)
    commands, exceptional = future(seed)
    records = []
    for idx, cmd in enumerate(commands):
        result = {}
        for name in ('graph', 'table'):
            shadow = active['matched'] if name == 'graph' else None
            cached = replay[idx][name]['events'] if replay is not None else None
            result[name] = run_game(seed, idx, cmd, active[name], shadow, model, text, judge, cached)
        records.append(result)
    return dict(earlier=price, reversal=exceptional, games=records)


def worker(args: tuple) -> dict:
    rank, model, replay = args
    text = json.loads(MARGINS.read_text())['margins']
    old = json.loads(LOG.read_text())['students']
    result = {}
    if replay:
        archived = json.loads(OUT.read_text())['streams']
        for seed in SEEDS[rank::2]:
            key = str(seed)
            result[key] = run_student(seed, old[key]['arms']['structured'], model, text,
                                      None, archived[key]['games'])
        return result
    with SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1) as e:
        for seed in SEEDS[rank::2]:
            key = str(seed)
            result[key] = run_student(seed, old[key]['arms']['structured'], model, text, e, None)
            print('complete', key, flush=True)
    return result


def validate(record: dict) -> None:
    b = GoBoard(10)
    for turn, move in enumerate(record['history']):
        checked(b.is_legal(move), 'invalid trajectory')
        if turn in AT:
            e = record['events'][AT.index(turn)]
            checked(e['pair'][e['commits'][0][0]] == move and
                    all(b.is_legal(a) for a in e['pair'] + e['clarify'] + [e['ref']]),
                    'illegal live action')
        b.play(move)
    checked(b.game_over and b.score()['margin_black'] == record['score'], 'invalid margin')


def summarize(data: dict) -> dict:
    rng = np.random.default_rng(23200)
    n = len(SEEDS)
    sw = rng.multinomial(n, np.full(n, 1./n), 5000)/n
    counts, measures = {}, {}
    masks = np.zeros((n, 4), bool)
    prior_cost = {a: 0 for a in NAMES}
    distinct = set()
    for i, seed in enumerate(SEEDS):
        person = data[str(seed)]
        masks[i, person['reversal']] = True
        for name in NAMES:
            prior_cost[name] += person['earlier'][name]
    for name in NAMES:
        stats = []
        for seed in SEEDS:
            rows = []
            for trial in data[str(seed)]['games']:
                rec = trial['graph' if name == 'matched' else name]
                if name != 'matched':
                    validate(rec)
                    for t in AT:
                        distinct.add(tuple(rec['history'][:t]))
                ix = int(name == 'matched')
                events = rec['events']
                rows.append([events[0]['correct'][ix], np.mean([e['correct'][ix] for e in events]),
                             sum(e['paid'] for e in events), len(rec['history']),
                             rec['score'], int(rec['score'] > 0), rec['drift']])
            stats.append(rows)
        x = np.array(stats)
        measures[name] = x
        counts[name] = dict(paid=int(x[:, :, 2].sum()), earlier=prior_cost[name],
                            max_drift=float(x[:, :, -1].max()))
        if name != 'matched':
            counts[name].update(length=x[:, :, 3].mean(), min=int(x[:, :, 3].min()),
                                max=int(x[:, :, 3].max()), wins=int(x[:, :, 5].sum()),
                                area=x[:, :, 4].mean())
    new = np.zeros_like(masks)
    new[:, :3] = True
    out = dict(cost=counts, unique=len(distinct), games=2*4*n, calls=2*4*n*len(AT))
    for name, mask in [('novel', new), ('ordinary', new & ~masks), ('exception', masks),
                       ('return', ~new), ('all', np.ones_like(masks))]:
        def summary(x: np.ndarray) -> dict:
            local = x[mask].reshape(n, -1, x.shape[-1]).mean(1)
            return {k:[z.mean(), *np.quantile(sw @ z, [.025, .975])]
                    for k, z in zip(('first', 'online', 'paid'), local.T[:3])}
        out[name] = {a:dict(means=summary(x), graph_minus=summary(measures['graph']-x))
                     for a, x in measures.items()}
    return out


def main(replay: bool = False) -> None:
    start = perf_counter()
    checked(digest(PLAN) == LOCK, 'changed plan')
    old = json.loads(LOG.read_text())
    model, key = prior()
    checked(old['proxy'] == key, 'different pretrained model')
    streams = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block in pool.map(worker, [(k, model, replay) for k in range(2)]):
            streams.update(block)
    result = summarize(streams)
    if replay:
        data = json.loads(OUT.read_text())
        checked(data['parent'] == digest(LOG) and data['summary'] == result and
                data['streams'] == json.loads(json.dumps(streams)), 'replay mismatch')
    else:
        data = dict(plan=LOCK, parent=digest(LOG), streams=streams, summary=result,
                    seconds=perf_counter()-start)
        OUT.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False)+'\n')
    print(result['cost'], result['novel'], flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
