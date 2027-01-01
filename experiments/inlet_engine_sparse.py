"""Independent high-noise direct votes to distinguish online correction from a fixed tree."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

import numpy as np

from experiments.inlet_engine import (
    DATA, MARGINS, ROOT, Student, SayuriGTPClient, checked, closest, digest, discover_sayuri_paths,
    environment, margin, menu, prior, target, task,
)
from experiments.inlet_engine_score import draws

PLAN = ROOT / 'analysis/inlet_engine_sparse_plan.md'
LOCK = '0eec6f1ec9a081425188eeac9f89770918258aa19aeb3af846a49dd057e04671'
OUTPUT = DATA / 'inlet_engine_sparse.json'
SEEDS = tuple(range(23201, 23233))
METHODS = ('graph', 'no_text', 'table', 'hard', 'soft')


def path(edges: list, src: int, dst: int, hard: bool) -> float:
    """Acyclic teacher graph. Multiply centered posterior probabilities along its unique path."""
    queue = [(src, 1.)]
    seen = set()
    while queue:
        i, p = queue.pop()
        if i == dst:
            return p
        seen.add(i)
        for a, b, value in edges:
            if a == i or b == i:
                near = b if a == i else a
                if near not in seen:
                    m = (1. if value >= 0 else -1.) if hard else value
                    queue.append((near, p*m))
    raise ValueError('Disconnected teaching graph')


def run(seed: int, model: tuple, judge, raw: dict, replay: list | None = None) -> dict:
    learners = {k: Student(k if k in METHODS[:3] else 'table') for k in METHODS}
    traces, history = {k: [] for k in METHODS}, {k: bytearray() for k in METHODS}
    refs, edges = [], []
    for phase, c in enumerate(environment(seed)[:15]):
        for name, s in learners.items():
            s.begin(c.speaker, c.phrase, margin(c, raw), phase < 7)
            if phase >= 7 and name in ('hard', 'soft'):
                m = path(edges, c.speaker, c.phrase+4, name == 'hard')
                s.prior = s.p = .5+.375*m
            traces[name].append([s.p])
        for j in range(1 if phase < 7 else 2):
            key = seed*10000 + phase*100+j
            b, pairs, z, slot = task(key, 1, model)
            actions = {}
            for name, s in learners.items():
                s.stopped = False  # Every policy buys this fixed scheduled bit.
                a, buy, _, response = s.offer(np.repeat(z, 9), slot)
                checked(a == response, "misaligned direct answer")
                checked(buy, 'missing purchase')
                actions[name] = a
                g = b.copy()
                g.play(pairs[0][a])
                g.play(menu(g, random.Random(900000+key), 1)[0])
                g.play(100)
                g.play(100)
                checked(g.game_over, 'unfinished')
                history[name].extend(g.move_history)
            ref = target(judge, b) if replay is None else replay[len(refs)]
            refs.append(ref)
            answer = closest([ref], pairs[0], 0) ^ slot ^ c.orientations[0]
            for name, s in learners.items():
                # The same ordered pair is used for the physical action and the paid vote.
                ok = bool(actions[name] == answer)
                s.settle(ok)
                traces[name][-1].extend([int(ok), s.p])
        if phase < 7:
            edges.append((c.speaker, c.phrase+4, 2.*learners['table'].p-1.))
        for s in learners.values():
            s.finish()
    return dict(refs=refs, rows=traces, trace={k:sha256(v).hexdigest() for k, v in history.items()})


def work(args: tuple) -> tuple:
    rank, model = args
    raw = json.loads(MARGINS.read_text())['margins']
    with SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1) as e:
        rows = {}
        for s in SEEDS[rank::2]:
            rows[str(s)] = run(s, model, e, raw)
        held = []
        for j in range(rank, 96, 2):
            b, _, _, _ = task(234000000+j, 8, model)
            held.append((j, target(e, b)))
        return rows, held


def report(rows: dict, model: tuple, held: list) -> dict:
    gain = []
    for j, ref in enumerate(held):
        b, pairs, votes, _ = task(234000000+j, 8, model)
        checked(b.is_legal(ref), 'invalid teacher reply')
        z = [closest([ref], p, 0)-.5 for p in pairs]
        gain.append(np.mean(np.sign(votes-.5)*z))
    rng = np.random.default_rng(23205)
    sw, bw = draws(rng, 32), draws(rng, 96)
    raw = json.loads(MARGINS.read_text())['margins']
    for s in SEEDS:
        old = rows[str(s)]
        checked(old == run(s, model, None, raw, old['refs']), 'mismatched sparse replay')
    signs = np.array([[1.-2.*c.orientations[0] for c in environment(s)[7:15]] for s in SEEDS])
    controls = {}
    for name in METHODS:
        v = np.array([rows[str(s)]['rows'][name][7:] for s in SEEDS])
        outcome = np.sign(v[:, :, -1]-.5)*signs
        controls[name] = dict(first=v[:, :, 1].mean(1), online=v[:, :, [1, 3]].mean((1, 2)),
                              exam=outcome.mean(1), polarity=.5+.5*outcome.mean(1))
    out = {}
    for name, metrics in controls.items():
        out[name] = {}
        for key, x in metrics.items():
            delta = controls['graph'][key] - x
            effect = sw @ delta
            scale = np.mean(gain) if key == 'exam' else 1.
            if key == 'exam':
                effect *= bw @ gain
            out[name][key] = dict(mean=float(x.mean()*scale+(.5 if key == 'exam' else 0.)),
                                  graph_minus=[delta.mean()*scale,*np.quantile(effect,[.025,.975])])
    return out


def main() -> None:
    checked(digest(PLAN) == LOCK, 'plan changed')
    model, h = prior()
    rows, refs = {}, [None]*96
    with ProcessPoolExecutor(max_workers=2) as pool:
        for part, held in pool.map(work, [(k, model) for k in range(2)]):
            rows.update(part)
            for idx, ref in held:
                refs[idx] = ref
    results = report(rows, model, refs)
    OUTPUT.write_text(json.dumps(dict(plan=LOCK, prior=h, students=rows, exams=refs, summary=results),
                                 separators=(',', ':'), allow_nan=False)+'\n')
    print(results)


if __name__ == '__main__':
    main()
