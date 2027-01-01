"""Compare unseen Chinese Go requests and identify unseen coach conventions from binary choices."""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import random

import numpy as np

from experiments.cove_query_encode import load, DETAIL
from experiments.keel_play import menu
from experiments.loom_study import raw
from experiments.shore_go import prefix
from mqr.studies import cove_query as model
from mqr.studies.cove_query_words import BOARD, COACH, HISTORY
from mqr.studies.loom_filter import OrthogonalDelay
from mqr.studies.loom_words import LAGS
from mqr.studies.prism_words import HISTORY as OLD_TIME, TACTIC as OLD_BOARD
from mqr.studies.tidal_words import ROOT, OUT

RESULT = OUT / 'cove_query.json'
STYLES = tuple(product((0, 1), repeat=4))
MODES = ('online', 'fresh', 'grammar', 'cut', 'queue')
SEED = 36600


def clear_scores(words: list[tuple], scores: dict) -> dict:
    """Grade distinct clear requests. An abstention counts as a miss for standalone rules."""
    found = []
    for field, target, phrase in words:
        x = scores[phrase]
        label = int(x.argmax())
        y = model.resolve(field, phrase, x)
        pred = int(y.argmax())
        found.append(dict(field=field, target=target, word=phrase, qwen=label,
                          syntax=model.lexical(field, phrase), hybrid=pred,
                          edited=bool(np.any(x != y))))
    keys = ('qwen', 'syntax', 'hybrid')
    counts = {k: sum(r[k] == r['target'] for r in found) for k in keys}
    counts.update(n=len(found), abstain=sum(r['syntax'] is None for r in found),
                  lost=sum(r['qwen'] == r['target'] != r['hybrid'] for r in found),
                  gained=sum(r['qwen'] != r['target'] == r['hybrid'] for r in found))
    return dict(count=counts, details=found)


def clear(scores: dict) -> dict:
    result = {}
    for task, fields in (('old', (OLD_BOARD, OLD_TIME)), ('new', (BOARD, HISTORY))):
        for field, block in enumerate(fields):
            for kind, idx in ([('all', slice(None))] if task == 'old' else
                              [('plain', slice(0, 6)), ('rival', slice(6, 8))]):
                words = [(field, i, w) for i, group in enumerate(block) for w in group[idx]]
                result[f'{task}_{field}_{kind}'] = clear_scores(words, scores)
    return result


def teacher(b, p: int) -> tuple:
    """Candidate measurements from Go rules and the full transcript, not the student's state."""
    def sq(q: int) -> int:
        return (q // 10 - p // 10)**2 + (q % 10 - p % 10)**2
    new = b.copy()
    new.play(p)
    chain, libs = new._group_and_liberties(new.board, p)
    i, j = divmod(p, 10)
    return (len(libs), len(chain), min(i, j, 9-i, 9-j),
            sum(b.board[q] == -1 and sq(q) == 1 for q in range(100)),
            sum(b.board[q] == 1 and sq(q) <= 5 for q in range(100)),
            (2*i-9)**2 + (2*j-9)**2,
            *(-sq(b.move_history[-lag]) for lag in LAGS))


def deck(seed: int, cards: int, points: int, seen: set) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Verify the active ring and a plain queue independently, then store [boards,pairs,12]."""
    rng = random.Random(seed)
    panels = [[], [], []]
    for i in range(cards):
        b = prefix(rng)
        for _ in range(2 * (i % 16)):
            b.play(menu(b, rng, 1)[0])
        key = tuple(b.board)
        assert key not in seen
        seen.add(key)
        pts = menu(b, rng, points)
        pairs = list(combinations(range(points), 2))
        direct = np.array([teacher(b, p) for p in pts])
        panels[0].append(np.array([direct[q] > direct[p] for p, q in pairs]))
        for queue in (False, True):
            ring = OrthogonalDelay(queue=queue)
            for p in b.move_history:
                ring.push(p)
            past = ring.query(LAGS)
            rows = np.stack([raw(b, [pts[p], pts[q]], past) for p, q in pairs])
            rows[:, 6:] *= -1.
            panels[1+queue].append(rows > 0)
    truth, ring, queue = map(np.array, panels)
    np.testing.assert_array_equal(truth, ring)
    np.testing.assert_array_equal(truth, queue)
    return truth, ring, queue


def task_axis(style: tuple, family: int, lesson: int) -> int:
    """Instructor-side latent code. Not given to the learner."""
    first, second = ((0, 1), (2, 5), (3, 4), (0, 0))[family]
    if family == 3:
        lag = (1, 2, 4, 8, 16, 8, 16)[lesson] * (1 + style[3])
        return LAGS.index(lag)
    return (first, second)[style[family]]


def teach(student, field: int, phrase: str, raw_scores, target: int, mode: str,
          panels: tuple, index: int) -> dict:
    """Calls the hidden teacher only for a selected query and after committing a prediction."""
    student.begin(field, phrase, raw_scores)
    before = int(student.posterior().argmax())
    bills = []
    for k in range(3):
        card = 3*index + k
        cols = slice(6*field, 6*field+6)
        choices = panels[2 if mode == 'queue' else 1][card, :, cols]
        if mode == 'cut' and field:
            choices = np.zeros_like(choices)
        ask = student.offer(choices)
        if ask is None:
            continue
        verdict = int(panels[0][card, ask.row, 6*field+target])
        bills.append([k, ask.row, ask.decision, verdict])
        student.answer(verdict)
    after = int(student.posterior().argmax())
    student.close()
    return dict(before=before, after=after, bills=bills)


def probe(style: tuple, profiles: dict, phase: int, family: int, scores: dict,
          test: tuple) -> dict:
    """No updates on blind prompts. Test boards are excluded from teaching and selection."""
    word = COACH[family][phase]
    field = int(family == 3)
    target = task_axis(style, family, phase)
    x = scores[word]
    oracle = model.Conventions()
    oracle.prob = np.array([float(s == style) for s in STYLES])
    addr = {k: int(p.predict(field, word, None if k == 'grammar' else x).argmax())
            for k, p in profiles.items()}
    hint = model.lexical(field, word)
    addr.update(raw=int(x.argmax()), syntax=hint,
                oracle=int(oracle.predict(field, word, x).argmax()), exact=target)
    actual = test[0][:, 0, 6*field+target]
    hits = {}
    for mode, axis in addr.items():
        if axis is None:
            hits[mode] = 0
            continue
        action = test[2 if mode == 'queue' else 1][:, 0, 6*field+axis]
        if mode == 'cut' and field:
            action = np.zeros_like(action)
        hits[mode] = int((action == actual).sum())
    return dict(field=field, word=word, target=target, addr=addr, hits=hits)


def one(style: tuple, replica: int, panels: tuple, test: tuple, scores: dict) -> dict:
    rng = random.Random(SEED + 100 + replica)
    profiles = {k: model.Conventions() for k in MODES}
    lessons = []
    for phase in range(3):
        for family in rng.sample(range(4), 4):
            phrase = COACH[family][phase]
            field = int(family == 3)
            target = task_axis(style, family, phase)
            traces = {}
            for mode in MODES:
                student = model.Conventions() if mode == 'fresh' else profiles[mode]
                traces[mode] = teach(student, field, phrase, None if mode == 'grammar' else scores[phrase],
                                     target, mode, panels, len(lessons))
            assert traces['queue'] == traces['online']
            lessons.append(dict(phase=phase, field=field, phrase=phrase, target=target, traces=traces))
    tests = [probe(style, profiles, phase, family, scores, test)
             for phase in range(3, 7) for family in range(4)]
    # Supplemental paid reset reference. Uses additional boards, not the final exam boards.
    for j, row in enumerate(tests):
        baseline = model.Conventions()
        trace = teach(baseline, row['field'], row['word'], scores[row['word']], row['target'],
                      'fresh', panels, len(lessons)+j)
        row['addr']['repay'] = trace['after']
        row['hits']['repay'] = int((test[1][:, 0, 6*row['field']+trace['after']] ==
                                    test[0][:, 0, 6*row['field']+row['target']]).sum())
        row['repay_bills'] = trace['bills']
        assert row['hits']['queue'] == row['hits']['online']
    return dict(replica=replica, bits=style, lessons=lessons, tests=tests,
                final={k: p.prob.tolist() for k, p in profiles.items()})


def summary(records: list[dict]) -> dict:
    def collect(rows: list, group: int | None = None) -> dict:
        tests = [t for r in rows for t in r['tests'] if group is None or t['field'] == group]
        result = dict(prompts=len(tests), choices=64*len(tests))
        for k in tests[0]['addr']:
            result[k] = dict(address=sum(t['addr'][k] == t['target'] for t in tests),
                             correct=sum(t['hits'][k] for t in tests))
        result['repay']['fees'] = sum(len(t['repay_bills']) for t in tests)
        return result

    def cost(rows: list, mode: str) -> dict:
        blks = [[l for r in rows for l in r['lessons'] if l['phase'] == j] for j in range(3)]
        trace = [[l['traces'][mode] for l in block] for block in blks]
        return dict(fees=[sum(len(t['bills']) for t in ts) for ts in trace],
                    pre=[sum(t['before'] == l['target'] for t, l in zip(ts, block))
                         for ts, block in zip(trace, blks)],
                    post=[sum(t['after'] == l['target'] for t, l in zip(ts, block))
                          for ts, block in zip(trace, blks)],
                    questions=[sum(b[2] == b[3] for t in ts for b in t['bills']) for ts in trace])

    styles = []
    for style in STYLES:
        rows = [r for r in records if tuple(r['bits']) == style]
        styles.append(dict(style=style, scores=collect(rows), online=cost(rows, 'online')))
    return dict(total=collect(records), board=collect(records, 0), time=collect(records, 1),
                budgets={mode: cost(records, mode) for mode in MODES}, styles=styles)


def run() -> dict:
    scores = load()
    clear_before = clear(scores)
    seen = set()
    test = deck(SEED + 300, 64, 2, seen)
    records = []
    for replica in range(8):
        panels = deck(SEED + replica, 3*(12+16), 8, seen)
        records.extend(one(style, replica, panels, test, scores) for style in STYLES)
    assert clear_before == clear(scores)
    inputs = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(), ROOT / 'mqr/studies/cove_query.py',
        ROOT / 'experiments/loom_study.py', ROOT / 'mqr/studies/loom_filter.py',
        ROOT / 'experiments/keel_play.py', ROOT / 'experiments/shore_go.py',
        ROOT / 'mqr/go.py', DETAIL)}
    return dict(inputs=inputs, clear=clear_before, distinct_boards=len(seen),
                records=records, summary=summary(records))


def main() -> None:
    result = run()
    data = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'
    if RESULT.exists():
        assert data == RESULT.read_text()
    else:
        RESULT.write_text(data)
    for k, v in result['clear'].items():
        print(k, v['count'])
    for k, v in result['summary'].items():
        if k != 'styles':
            print(k, v)


if __name__ == '__main__':
    main()
