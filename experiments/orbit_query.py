"""E10c. Fit the reward of each possible old write/read path from the same paid answers."""
from __future__ import annotations

import json

import numpy as np

from experiments.orbit_arena import draw
from experiments.orbit_online import DATA, ROOT, inputs, load, version
from mqr.studies.orbit_state import Encoder
from mqr.studies.orbit_loop import PROMPTS
from mqr.studies.relay_language import unit, lexemes
from mqr.studies.relay_student import phase_states

NEW = [f'During the {position} set of four turns, check the {axis} for the first Black stone.'
       for position in ('initial', 'middle', 'third') for axis in ('upper half', 'right half')]
TEXT = PROMPTS+NEW
CACHE = DATA/'orbit_query.npz'
MODES = ('cue', 'split', 'nearest', 'last', 'lexical', 'bag')


def prepare() -> None:
    from experiments.bridge_qwen import load_frozen, DEFAULT_MODEL
    from experiments.relay_language import encode, PREFIX, SUFFIX
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    x = encode(model, tokenizer, [PREFIX+q+SUFFIX for q in TEXT], 'cuda')
    words = [lexemes(q) for q in TEXT]
    vocab = sorted({t for row in words[:18] for t in row})
    x['bag'] = unit(np.array([[row.count(w) for w in vocab] for row in words], dtype=float))
    np.savez(CACHE, text=TEXT, **{k: x[k] for k in ('cue', 'lexical', 'last', 'bag')})


def route(keys: np.ndarray, votes: np.ndarray, counts: np.ndarray, policy: str) -> np.ndarray:
    """Fit on offered wording vectors and [3,4] signed reward correlations, no semantic metadata."""
    take = np.flatnonzero(counts)
    if not len(take):
        return np.zeros(len(keys), dtype=int)
    x = keys[take]
    y = votes[take]/counts[take, None, None]
    if policy == 'nearest':
        return y.reshape(len(x), -1)[(keys @ x.T).argmax(1)].argmax(1)
    center = x.mean(0)
    x = x-center
    if policy == 'split':
        goal = np.column_stack((y.max(2), y.max(1)))
    else:
        goal = y.reshape(len(x), -1)
    offset = goal.mean(0)
    alpha = np.linalg.solve(x @ x.T+.01*np.eye(len(x)), goal-offset)
    scores = (keys-center) @ x.T @ alpha+offset
    if policy == 'split':
        return scores[:, :3].argmax(1)*4+scores[:, 3:].argmax(1)
    return scores.argmax(1)


def deploy(book, event: np.ndarray, moves: np.ndarray, index: int) -> np.ndarray:
    """Select before reading. Only four events of the requested interval reach the ring."""
    k, atom = divmod(int(index), 4)
    v = event[np.arange(4) % 2, moves[:, k*4:k*4+4]]
    state = phase_states(v, (4,))[4]
    return book.bits(state)[:, atom]


def panel(seed: int) -> list:
    rows = {}
    for j in range(500):
        ep = draw(seed*10000+100+j, 30)
        rows.setdefault(tuple((ep.truth[0, :, 0]*ep.truth[0, :, 1]).tolist()), ep)
        if len(rows) == 8:
            return list(rows.values())
    raise RuntimeError('Incomplete panel')


def metrics(chosen: np.ndarray, preds: np.ndarray, y: np.ndarray) -> dict:
    role = np.arange(len(chosen)) % 6
    correct = (preds[:, chosen] == y[:, role]).mean(0)
    located = chosen//4 == role//2
    out = {}
    for group, idx in [('seen', slice(0, 18)), ('near', slice(18, 24)), ('far', slice(24, 30)),
                       ('new', slice(30, 36)), ('held', slice(18, 36))]:
        out[group] = dict(accuracy=float(correct[idx].mean()), slot=float(located[idx].mean()))
    return dict(**out, selected=chosen.tolist(), scores=correct.tolist())


def run(seed: int, keys: dict, event: np.ndarray) -> dict:
    source = seed-1200
    book = load((DATA/f'weave_banks_{source}.e9').read_bytes(), version()).book
    encoder = Encoder(book, event)
    rng = np.random.default_rng(seed)
    schedule = np.concatenate([rng.permutation(18) for _ in range(3)])
    exams = panel(seed)
    test = np.vstack([ep.moves for ep in exams])
    oracle = np.concatenate([ep.truth[:, :, :2] for ep in exams]).reshape(-1, 6)
    # Offline grading reuses the 12 possible single-interval rollouts.
    pred = np.stack([deploy(book, event, test, k) for k in range(12)], axis=1)
    votes, counts = np.zeros((18, 3, 4)), np.zeros(18, dtype=int)
    results = {mode: dict(online=[], exams=[]) for mode in MODES}
    for j, instruction in enumerate(schedule):
        ep = draw(seed*10000+j, j % 6 * 2)
        shadow = encoder.encode(ep.moves, (0, 1, 2)).bits
        truths = ep.truth[:, instruction % 6//2, instruction % 2]
        plans = {mode: route(keys.get(mode, keys['cue']), votes, counts, mode) for mode in MODES}
        actions = {}
        for mode, mapping in plans.items():
            chosen = int(mapping[instruction])
            a = deploy(book, event, ep.moves, chosen)
            if not np.array_equal(a, shadow.reshape(16, -1)[:, chosen]):
                raise ValueError('Deployment and shadow differ')
            turn = ep.fork()
            turn.play(a)
            turn.reply()
            turn.finish(np.ones(16, dtype=int))
            actions[mode] = a, turn
        for mode, (a, turn) in actions.items():
            verdict = turn.feedback(truths, np.ones(16, dtype=bool))
            y = np.where(verdict, a, -a)
            if not np.array_equal(y, truths):
                raise ArithmeticError('Different paid targets')
            results[mode]['online'].append(sum(verdict))
        votes[instruction] += (shadow*y[:, None, None]).sum(0)
        counts[instruction] += len(y)
        if (j+1) % 18 == 0:
            for mode in MODES:
                mapping = route(keys.get(mode, keys['cue']), votes, counts, mode)
                results[mode]['exams'].append(metrics(mapping, pred, oracle))
    return dict(seed=seed, source=source, paid=int(counts.sum()), modes=results,
                order=schedule.tolist(), votes=votes.astype(int).tolist())


def main() -> None:
    if not CACHE.exists():
        prepare()
    with np.load(CACHE, allow_pickle=False) as bank:
        if bank['text'].tolist() != TEXT:
            raise ValueError('Wrong instruction vocabulary')
        keys = {k: bank[k] for k in ('cue', 'lexical', 'last', 'bag')}
    event = inputs()[0]
    rows = [run(seed, keys, event) for seed in range(10501, 10533)]
    means = {}
    for mode in MODES:
        exams = [r['modes'][mode]['exams'] for r in rows]
        means[mode] = {g: {k: np.mean([[x[g][k] for x in e] for e in exams], 0).tolist()
                           for k in ('accuracy', 'slot')} for g in ('seen', 'near', 'far', 'new', 'held')}
        means[mode]['online'] = float(np.mean([r['modes'][mode]['online'] for r in rows])/16)
        print(mode, means[mode]['held'], means[mode]['seen'])
    (ROOT/'analysis/results/orbit_query.json').write_text(json.dumps(
        dict(text=TEXT, summary=means, students=rows), allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
