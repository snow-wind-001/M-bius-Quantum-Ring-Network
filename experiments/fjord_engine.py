"""E22. Historical label accounting, policy proxy fitting and fresh off-trajectory exams."""
from __future__ import annotations

from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn

from experiments.estuary_engine import (
    Course, DATA, Delay, GoBoard, LENGTHS, OUT as PRIOR, PAIRS, ROOT, SEEDS, TEXT,
    SayuriGTPClient, closest, digest, discover_sayuri_paths, draw, features, menu, target,
)
from mqr.studies.fjord_engine import (
    COARSE, HISTORY, Evidence, bisectors, distribution, predict, spatial,
)

PLAN = ROOT / 'analysis/fjord_engine_plan.md'
PLAN_SHA = '426628f8d877f67e31e9e51fc944ea13272ab53d50b74d3572782d0269d95dc8'
OLD_SHA = 'e035b33d205fb251ad508a8176972ce43d59520abf79847d670379ec1657c1ca'
TRAINING = DATA / 'fjord_engine_prior.json'
OUT = DATA / 'fjord_engine.json'
DEPTH = LENGTHS + (24, 40)
KINDS = ('rich', 'board', 'geometry', 'bit')


def contract() -> dict:
    if digest(PLAN) != PLAN_SHA or digest(PRIOR) != OLD_SHA:
        raise ValueError('Data or plan changed')
    old = json.loads(PRIOR.read_text())
    if digest(TEXT) != old['language'] or [digest(x) for x in discover_sayuri_paths()] != old['engine']:
        raise ValueError('Teacher or text model changed')
    return old


def historical() -> tuple:
    """Only the 1,024 previously queried board prefixes. Old exam records stay unused."""
    old = contract()
    records = []
    for seed in SEEDS:
        log = old['rows'][str(seed)]['history']
        for i, ref in enumerate(log):
            phase, j = divmod(i, 16)
            b, d, r = draw(seed*1000 + phase*100 + j, phase)
            pair = menu(b, r, 2)
            x, legal = spatial(b, d)
            vote = bisectors(np.array([pair]))[0]
            if not legal[ref] or vote[ref] != closest([ref], pair, 0):
                raise ValueError('Historical coordinate does not match original game')
            records.append((x, legal, vote, ref, vote[ref]))
    if len(records) != 1024:
        raise ValueError('Missing history')
    return tuple(torch.tensor(np.stack(row)) for row in zip(*records))


def width(name: str, d: int) -> int:
    return COARSE if name == 'geometry' else d-HISTORY if name == 'board' else d


def fit(name: str, data: tuple) -> tuple:
    x, legal, vote, ref, bit = data
    torch.manual_seed(22112)
    size = width(name, x.shape[-1])
    x = x[:, :, :size].contiguous()
    model = nn.Sequential(nn.Linear(size, 32), nn.SiLU(), nn.Linear(32, 16),
                          nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01)
    labels = (vote == bit[:, None])
    best = None
    curve = []
    for epoch in range(1, 61):
        def logits(index):
            return model(x[index]).squeeze(-1).masked_fill(~legal[index], -1.e6)
        for idx in torch.randperm(768).split(32):
            field = logits(idx)
            in_event = field.masked_fill(~labels[idx], -1.e6)
            if name == 'bit':
                loss = (field.logsumexp(1) - in_event.logsumexp(1)).mean()
            else:
                loss = nn.functional.cross_entropy(field, ref[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 3:
            continue
        with torch.no_grad():
            z = logits(slice(768, None))
            for temp in (.75, 1., 1.25, 1.5, 2.):
                probs = (z / temp).softmax(1)
                chosen = (probs * labels[768:]).sum(1)
                err = float(-chosen.clamp_min(1.e-9).log().mean())
                select = err if name == 'bit' else float(nn.functional.cross_entropy(z / temp, ref[768:]))
                rec = dict(epoch=epoch, temperature=temp, objective=select, nll=err,
                           accuracy=float((chosen > .5).float().mean()))
                if name != 'bit':
                    rec['exact'] = float((z.argmax(1) == ref[768:]).float().mean())
                curve.append(rec)
                if best is None or select < best[0]['objective']:
                    best = (rec, [p.detach().numpy().copy() for p in model.parameters()])
    return dict(name=name, parameters=sum(p.numel() for p in model.parameters()),
                chosen=best[0], curve=curve), best[1]


def train() -> tuple:
    torch.set_num_threads(1)
    data = historical()
    weights, info = {}, {}
    for name in KINDS:
        t = perf_counter()
        info[name], weights[name] = fit(name, data)
        print(name, info[name]['chosen'], perf_counter()-t, flush=True)
    return weights, info

FROZEN = ROOT / 'analysis/fjord_engine_frozen.md'
LOCK = '0060e6e4ef9e5cc262b360b2ea6e91d5e1a592469aa05cacbdf6b30482cd67b7'
LOG = DATA / 'fjord_engine_games.json'
FRESH = tuple(range(22301, 22317))
N_EXAM = 96
ARMS = ('auto', 'same', 'all', 'reset', 'frozen', 'independent', 'point', 'bit', 'spacing', 'legacy')


def opening(key: int, phase: int) -> tuple:
    b, d, r = GoBoard(10), Delay(8), random.Random(key)
    for _ in range(DEPTH[phase]):
        move = menu(b, r, 1)[0]
        b.play(move)
        d.push(move)
    return b, d, r


def audit(seed: int, phase: int, raw: dict) -> tuple:
    order = [0, 1]
    random.Random(seed*100 + phase).shuffle(order)
    margins = np.array([raw[PAIRS[phase][k]] for k in order])
    return order, margins


def package() -> tuple:
    if digest(FROZEN) != LOCK:
        raise ValueError('Changed design')
    w, info = train()
    old = json.loads(TRAINING.read_text())
    if info != old['models']:
        raise ValueError('Different historical model fit')
    models = {k: (w[k], info[k]['chosen']['temperature']) for k in KINDS}
    hashes = {k: sha256(b''.join(v.tobytes() for v in w[k])).hexdigest() for k in KINDS}
    return models, hashes


def course(name: str, margins: np.ndarray, past):
    if name == 'legacy':
        return Course(margins, past)
    if name in ('same', 'reset', 'frozen'):
        past = None
    return Evidence(margins, past, complementary=name != 'independent', point=name == 'point')


def copy_state(pupil) -> np.ndarray:
    if isinstance(pupil, Evidence):
        return pupil.read().copy()
    return np.column_stack((pupil.mass, pupil.w))


def play(seed: int, models: dict, judge, audit_log: list | None = None) -> tuple:
    """Teachers are called only after every branch has ended its game. No exam data accepted."""
    raw = json.loads(TEXT.read_text())['margins']
    archived = {name: [] for name in ARMS}
    trajectory = {name: [] for name in ARMS}
    rows = {name: [] for name in ARMS}
    answers, used = [], []
    for phase in range(6):
        order, margins = audit(seed, phase, raw)
        learners, actions, wins, costs = {}, {}, {}, {}
        for name in ARMS:
            past = archived[name][-1] if phase else None
            learners[name] = course(name, margins, past)
            trajectory[name].append([copy_state(learners[name])])
            actions[name], wins[name], costs[name] = bytearray(), [], []
        for tick in range(16):
            key = seed*1000 + 100*phase + tick
            b, d, r = opening(key, phase)
            pair, truth_slot = menu(b, r, 2), r.randrange(2)
            slot = order.index(truth_slot)
            x, valid = spatial(b, d)
            region = bisectors(np.array([pair]))[0]
            legacy = features(b.board, d, pair)
            votes = {}
            for family in ('rich', 'bit'):
                net, temp = models[family]
                votes[family] = np.clip(predict(net, x, valid, temp) @ region, 0., 1.)
            choices = {}
            used.append(sha256(bytes(b.move_history)).hexdigest())
            for name, model in learners.items():
                if name == 'legacy':
                    choices[name] = model.offer(legacy, slot, None)
                else:
                    purchase = None
                    if name in ('same', 'independent', 'point'):
                        purchase = choices['auto'][1]
                    if name in ('all', 'reset'):
                        purchase = True
                    if name == 'frozen':
                        purchase = False
                    if name == 'spacing':
                        purchase = tick % 2 == 0
                    z = votes['bit' if name == 'bit' else 'rich']
                    choices[name] = model.offer(z, slot, purchase)
                move, buy, _ = choices[name]
                game = b.copy()
                game.play(pair[move])
                game.play(menu(game, random.Random(key+910000), 1)[0])
                game.play(100)
                game.play(100)
                if not game.game_over or len(game.move_history) != DEPTH[phase]+4:
                    raise ArithmeticError('Truncated episode')
                actions[name].extend([*game.move_history, int(buy)])
                costs[name].append(int(buy))
            # No learner may receive a verdict or commit a different action after this point.
            ref = target(judge, b) if audit_log is None else audit_log[len(answers)]
            if not valid[ref] or region[ref] != closest([ref], pair, 0):
                raise ArithmeticError('Invalid teacher target')
            answers.append(ref)
            answer = int(region[ref]) ^ truth_slot
            for name, model in learners.items():
                choice, paid, _ = choices[name]
                correct = bool(choice == answer)
                wins[name].append(int(correct))
                model.settle(correct if paid else None)
                if paid:
                    trajectory[name][phase].append(copy_state(model))
        for name, model in learners.items():
            if model.paid != sum(costs[name]) or model.pending is not None:
                raise ArithmeticError('Unsettled bill')
            if name in ('same', 'independent', 'point') and costs[name] != costs['auto']:
                raise ArithmeticError('Unmatched query')
            archived[name].append(model)
            for i, past in enumerate(archived[name]):
                if not np.array_equal(copy_state(past), trajectory[name][i][-1]):
                    raise ArithmeticError('Archived policy drift')
            stop = getattr(model, 'stop', None) if name in ('auto', 'bit') else None
            if stop is not None and any(costs[name][stop:]):
                raise ArithmeticError('Bought after stopping')
            rows[name].append(dict(trace=sha256(actions[name]).hexdigest(), paid=costs[name],
                                   success=wins[name], step=model.step, stop=stop))
    return dict(labels=answers, students=rows), trajectory, used


def worker(args: tuple) -> tuple:
    block, models = args
    logs, held = {}, []
    with SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1) as e:
        for seed in FRESH[block::2]:
            row, _, _ = play(seed, models, e)
            logs[str(seed)] = row
            print('committed', seed, flush=True)
        # Separate exam prefixes and outcomes. Never fed to play().
        for phase in range(block, 6, 2):
            labels = []
            for j in range(N_EXAM):
                b, _, _ = opening(22900000 + phase*100 + j, phase)
                labels.append(target(e, b))
            held.append((phase, labels))
            print('panel', phase, flush=True)
        return logs, held, e.engine_version


def interact() -> None:
    from concurrent.futures import ProcessPoolExecutor

    start = perf_counter()
    models, weights = package()
    generated = perf_counter()
    rows, exams = {}, [None] * 6
    with ProcessPoolExecutor(max_workers=2) as pool:
        for part, held, version in pool.map(worker, [(k, models) for k in range(2)]):
            rows.update(part)
            for phase, values in held:
                exams[phase] = values
    if len(rows) != len(FRESH) or not all(len(v) == N_EXAM for v in exams):
        raise ArithmeticError('Missing logs')
    data = dict(plan=PLAN_SHA, frozen=LOCK, prior=OLD_SHA, text=digest(TEXT),
                engine=[digest(x) for x in discover_sayuri_paths()], version=version,
                model=weights, activities=rows, exams=exams,
                training_seconds=generated-start, interaction_seconds=perf_counter()-generated)
    LOG.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False)+'\n')


def main() -> None:
    """CLI requires an explicit choice to regenerate the live interaction record."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'interact'))
    if parser.parse_args().action == 'fit':
        _, info = train()
        TRAINING.write_text(json.dumps(dict(plan=PLAN_SHA, prior=OLD_SHA, models=info), indent=2)+'\n')
    else:
        interact()


if __name__ == '__main__':
    main()
