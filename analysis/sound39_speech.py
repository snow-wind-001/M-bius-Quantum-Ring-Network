"""Post hoc E39A. Change only the semantic query, keeping the course key and readout fixed."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.sound39_score import L, R, build_exam, env, panel, run

DATA = Path(__file__).resolve().parent / 'results'
OUT = DATA / 'sound39_speech.json'
N, TASKS, OPENINGS, PAIRS = 18, 9, 120, 360
DRAWS = 2500
SEED = 390071
STUDENT = np.arange(N)[:, None, None]
TASK = np.arange(TASKS)[None, :, None]


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def score_bank() -> tuple:
    """For each student and true intent, tabulate all nine possible query choices."""
    path = DATA / 'sound39_score.npz'
    source = json.loads(path.with_suffix('.json').read_bytes())
    require(source['arrays'] == digest(path) and source['exam'] == digest(panel.BANK), 'score source')
    with np.load(path, allow_pickle=False) as saved:
        weights = saved['bank_end']
        expected = saved['bank_hits'][:, :, -1]
    x, y, tie, _ = build_exam(panel.load())
    require(weights.shape == (N, TASKS, 6) and x.shape == (9, 360, 16, 6)
            and y.shape == (9, 360, 16, 3) and np.isfinite(weights).all(), 'readout dimensions')
    lang = env.lang.load()
    queries = {name: np.empty((N, TASKS), int) for name in ('original', 'reserved', 'semantic')}
    hits = np.empty((N, TASKS, TASKS, OPENINGS), int)
    changed = np.empty((N, TASKS, TASKS, TASKS), int)
    for i, seed in enumerate(run.SEEDS):
        assigned = set()
        for j, (target, words, alternate, private) in enumerate(run.scene.tasks(seed)):
            label = env.AXES.index(target)
            require(label not in assigned and label == 3 * target[0] + target[1], 'intent order')
            assigned.add(label)
            for key, phrase in (('original', words), ('reserved', alternate)):
                queries[key][i, label] = env.AXES.index(tuple(lang[k] for k in phrase))
            queries['semantic'][i, label] = label
            # The answer always uses the assigned intent and the original private preference.
            v = y[label] @ private
            truth = np.where(v[:, R] == v[:, L], tie, v[:, R] > v[:, L])
            scores = x @ weights[i, j]
            predict = scores[:, :, R] - scores[:, :, L] > 1.e-12
            hits[i, label] = (predict == truth).reshape(9, OPENINGS, PAIRS).sum(2)
            np.testing.assert_array_equal(hits[i, label, queries['original'][i, label]], expected[i, j])
            for q in range(TASKS):
                changed[i, label, q] = (predict != predict[q]).sum((1, 2))
        require(len(assigned) == TASKS, 'missing intent')
    require(len(run.SEEDS) == N, 'student count')
    return queries, hits, changed


def intervals(x: np.ndarray) -> list:
    return [float(x[0]), *np.quantile(x[1:], [.025, .975]).tolist()]


def batch(queries: dict, hits: np.ndarray, changed: np.ndarray, extra: bool) -> dict:
    """Use shared resampling of students, openings and whole wording families."""
    name = 'sound39_text_extra_routes' if extra else 'sound39_text_routes'
    archive = json.loads((DATA / f'{name}.json').read_bytes())
    stem = 'sound39_text_transfer' if extra else 'sound39_text'
    text = json.loads((DATA / f'{stem}.json').read_bytes())['new' if extra else 'evaluations']
    require(archive['plan'] == digest(DATA.parent / f'{stem}_plan.md'), 'text plan')
    types = archive['types']
    k = len(types)
    require(k == (4 if extra else 8) and set(text) == set(archive['routes']), 'variant coverage')
    size = N * TASKS * k
    total = size * OPENINGS * PAIRS
    choices = {m: np.repeat(q[:, :, None], k, axis=2) for m, q in queries.items()}
    for method, raw in archive['routes'].items():
        route = np.asarray(raw)
        require(route.dtype.kind in 'iu' and route.shape == (TASKS, k, 2)
                and np.all((route >= 0) & (route < 3)), f'invalid query {method}')
        code = route @ np.array([3, 1])
        choices[method] = np.broadcast_to(code, (N, TASKS, k))
        correct = code == np.arange(TASKS)[:, None]
        gold = text[method]
        require(correct.sum() == gold['total' if extra else 'joint'], 'semantic hits')
        require(correct.sum(0).tolist() == gold['joint' if extra else 'by_word'], 'variant hits')

    rng = np.random.default_rng(SEED)

    def weights(count):
        return np.vstack((np.ones(count), rng.multinomial(count, np.full(count, 1 / count), DRAWS)))

    student, opening, wording = weights(N), weights(OPENINGS), weights(k)
    combined = (student[:, :, None] * wording[:, None, :]).reshape(DRAWS + 1, -1)
    estimates, rows = {}, {}
    for method, q in choices.items():
        selected = hits[STUDENT, TASK, q]
        units = selected.sum(1).reshape(N * k, OPENINGS).astype(float)
        accuracy = ((opening @ units.T) * combined).sum(1) / total
        estimates[method] = accuracy
        right = q == TASK
        rows[method] = dict(accuracy=intervals(accuracy), hits=int(selected.sum()),
                            semantic_count=int(right.sum()), semantic_rate=float(right.mean()),
                            time_rate=float((q // 3 == TASK // 3).mean()),
                            space_rate=float((q % 3 == TASK % 3).mean()),
                            by_variant_accuracy=(selected.mean((0, 1, 3)) / PAIRS).tolist(),
                            by_variant_semantic=right.mean((0, 1)).tolist(), compare={})
        if method not in queries:
            rows[method]['semantic_phrases'] = int(right[0].sum())
    # For binary answers the net gain and disagreement determine both directions exactly.
    for method, q in choices.items():
        for ref in ('original', 'reserved', 'semantic', 'qwen', 'online'):
            other = choices[ref]
            switches = changed[STUDENT, TASK, q, other]
            diff = hits[STUDENT, TASK, q].sum(-1) - hits[STUDENT, TASK, other].sum(-1)
            require(np.all(switches >= abs(diff)) and np.all((switches + diff) % 2 == 0),
                    'binary disagreement accounting')
            repaired = (switches + diff) // 2
            harmed = switches - repaired
            require(int(diff.sum()) == rows[method]['hits'] - rows[ref]['hits'], 'net correction')
            rows[method]['compare'][ref] = dict(
                delta=intervals(estimates[method] - estimates[ref]),
                queries_changed=int((q != other).sum()),
                queries_repaired=int(((q == TASK) & (other != TASK)).sum()),
                queries_harmed=int(((q != TASK) & (other == TASK)).sum()),
                predictions_changed=int(switches.sum()), repaired=int(repaired.sum()),
                harmed=int(harmed.sum()), net=int(diff.sum()), changed_rate=float(switches.sum() / total),
                by_variant_net=diff.sum((0, 1)).tolist())
    return dict(types=types, phrases=TASKS * k, student_phrases=size, pair_predictions=total,
                methods=rows)


def main() -> None:
    queries, hits, changed = score_bank()
    files = ['sound39_score.npz', 'sound39_score.json', 'sound39_exam.json', 'berth_text.json',
             'sound39_text_routes.json', 'sound39_text_extra_routes.json',
             'sound39_text.json', 'sound39_text_transfer.json']
    result = dict(inputs={name: digest(DATA / name) for name in files}, code=digest(Path(__file__)),
                  scorer=digest(Path(__file__).with_name('sound39_score.py')), seed=SEED, draws=DRAWS,
                  student_count=N, openings=OPENINGS, post_hoc=True,
                  original_key_fixed=True, weights='bank_end',
                  main=batch(queries, hits, changed, False), extra=batch(queries, hits, changed, True))
    if OUT.exists():
        require(json.loads(OUT.read_bytes()) == result, 'non-reproducible analysis')
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=1, allow_nan=False)
    for key in ('main', 'extra'):
        for m, row in result[key]['methods'].items():
            print(key, m, row.get('semantic_phrases'), row['accuracy'][0],
                  row['compare']['original']['net'])


if __name__ == '__main__':
    main()
