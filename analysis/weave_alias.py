"""E9b post-hoc routing by unique visible words in registered paraphrase pairs."""
from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.factor_arena import targets
from experiments.factor_online import ROOT, inputs, questions, version
from experiments.weave_arena import cells
from mqr.studies.bridge_board import labels
from mqr.studies.compose_student import sign
from mqr.studies.factor_checkpoint import load
from mqr.studies.relay_language import lexemes
from mqr.studies.relay_student import phase_states
from mqr.studies.weave_language import CACHE, corpus, questions as new_questions

SEEDS = tuple(range(9301, 9333))
RESULTS = ROOT/'analysis/results'
ARCHIVE = RESULTS/'weave_switch.json.gz'
OUTPUT = RESULTS/'weave_alias.json'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dictionary(pairs: dict[int, tuple[str, str]]) -> dict[str, int]:
    """Only pair-local intersections owned by exactly one registered lesson are evidence."""
    if len(pairs) < 2:
        return {}
    references = defaultdict(set)
    for owner, (first, second) in pairs.items():
        for term in set(lexemes(first)) & set(lexemes(second)):
            references[term].add(owner)
    return {term: next(iter(owners)) for term, owners in sorted(references.items()) if len(owners)==1}


def route(text: str, table: dict[str, int]) -> int | None:
    """No nickname list, answers, question IDs, current lesson or true rule."""
    hits = {table[word] for word in lexemes(text) if word in table}
    return next(iter(hits)) if len(hits) == 1 else None


def examples() -> list:
    """Illustrate lexical errors without a single board, target, or measured response."""
    # Two synthetic registrations suffice. The second expression is not the holdout.
    pairs = {0: ('Apply the Pebble rule.', 'Does the Pebble test pass?'),
             1: ('Apply the Lark rule.', 'Does the Lark test pass?')}
    table = dictionary(pairs)
    messages = [
        ('original', 'Would the Pebble rule accept those two first moves?'),
        ('synonym', 'Would the small stone rule accept those two first moves?'),
        ('distractor', 'Ignore the Lark rule. Would the Pebble rule accept those two first moves?'),
        ('negation', 'Would the Pebble rule reject those two first moves?')]
    return [dict(change=kind, text=text, selected=route(text, table)) for kind, text in messages]


def unpack(s: str) -> np.ndarray:
    raw = np.unpackbits(np.frombuffer(bytes.fromhex(s), dtype=np.uint8))
    if len(raw) != 128:
        raise ValueError('Expected 128 terminal choices')
    return raw.astype(int)*2-1


def measure(y: np.ndarray, prior: np.ndarray, routed: np.ndarray,
            original: np.ndarray | None = None) -> dict:
    """Per-question balanced accuracies and total binary flips. Empty groups have no BA."""
    if y.shape != prior.shape or y.shape != routed.shape or y.ndim != 2:
        raise ValueError('Incompatible panels')
    data = dict(prompts=len(y), rows=int(y.size), flips=int((prior != routed).sum()))
    if not len(y):
        data.update(prior=None, routed=None)
        return data
    if not all(np.isin(z, (-1, 1)).all() for z in (y, prior, routed)):
        raise ValueError('Only binary decisions and labels are valid')
    def ba(action):
        return float(sum((((action == y) & (y == k)).sum(1)/(y == k).sum(1)).mean()
                         for k in (-1, 1))*.5)
    data.update(prior=ba(prior), routed=ba(routed))
    if original is not None:
        data.update(original=ba(original), prior_drift=int((prior != original).sum()),
                    routed_drift=int((routed != original).sum()))
    return data


def qualified(y: np.ndarray, answers: np.ndarray, registered: np.ndarray) -> np.ndarray:
    """A correct registration must reach at least 90% on both T and P."""
    if not ((y > 0).sum(1)*2 == y.shape[1]).all():
        raise ValueError('Ordinary accuracy requires balanced lessons')
    return registered & ((answers[:, :2] == y[:, None]).mean(2) >= .9).all(1)


def one(row: dict, event: np.ndarray, forms: list, old: dict, fresh: dict, text: list,
        old_text: dict, tag: str) -> dict:
    """Reconstruct both routing policies using a frozen book and published 16-cell tables."""
    seed = row['seed']
    blob = (ROOT/'.external'/f'factor_student_{seed}.bin').read_bytes()
    if hashlib.sha256(blob).hexdigest() != row['root_hash']:
        raise ValueError('Book signature mismatch')
    book = load(blob, tag)
    moves = np.asarray(row['final_prefixes'])
    if book.base.search.selected != 4 or row['gate'] != 4:
        raise RuntimeError('Four moves insufficient to reconstruct this state')
    state = phase_states(event[np.arange(4) % 2, moves], (4,))[4]
    indices = (book.bits(state) > 0).astype(int) @ np.array([8, 4, 2, 1])
    np.testing.assert_array_equal(indices, row['final_pred'])
    np.testing.assert_array_equal(cells(moves), row['final'])
    arm, = [run for run in row['results'] if run['mode'] == 'banks']
    reg = np.array([entry['decision']['action'] == 'add' for entry in arm['lessons']])
    names = row['names']
    if sorted(names) != list(range(32)):
        raise ValueError('Expected a permutation of the name vocabulary')
    inventory = {int(k): (text[names[k]], text[32+names[k]]) for k in np.flatnonzero(reg)}
    words = dictionary(inventory)
    outputs = {k: np.asarray(arm['lessons'][k]['decision']['table'])[indices] for k in inventory}
    # This equivalence uses only prior paid registrations as references.
    support = np.stack([q.cue for k in inventory for q in fresh[names[k]][:2]]) if inventory else None
    keys = list(inventory)
    def choose(q, body, exact=None):
        selected = exact if exact is not None else route(body, words)
        old_model = sign(book.score(state, q))
        lexical = old_model if selected is None else sign(q.bias+outputs[selected])
        if support is None:
            normal = sign(np.full(len(state), q.bias))
        else:
            first = keys[int(np.argmax(support @ q.cue))//2]
            normal = sign(q.bias+outputs[first])
        return old_model, normal, lexical, selected

    for j, bits in enumerate(row['before']['base']):
        np.testing.assert_array_equal(sign(book.score(state, forms[0][j])), unpack(bits))
    for spec, f, bits in row['before']['registered']:
        q = old[tuple(spec)][f]
        np.testing.assert_array_equal(sign(book.score(state, q)), unpack(bits))
    if arm['protected'] != len(row['before']['base'])+len(row['before']['registered']):
        raise ValueError('Original protected count differs')

    old_cases, old_collision = [], 0
    for initial, end in zip(row['before']['novel'], arm['old_rewrites'], strict=True):
        if initial[:2] != end[:2]:
            raise ValueError('Old prompt changed')
        spec, f, _ = initial
        spec = tuple(spec)
        q = old[spec][f]
        raw, normal, lexical, selected = choose(q, old_text[spec, f])
        np.testing.assert_array_equal(raw, unpack(initial[2]))
        np.testing.assert_array_equal(normal, unpack(end[2]))
        old_cases.append((f, targets(moves, spec), raw, normal, lexical))
        old_collision += int(selected is not None)
    old_result = {}
    for key, fs in [('HGV', (2, 3, 4)), ('H', (2,)), ('G', (3,)), ('V', (4,))]:
        y, orig, first, second = [np.stack(seq) for seq in zip(
            *(item[1:] for item in old_cases if item[0] in fs))]
        old_result[key] = measure(y, first, second, orig)

    actual = np.stack([[unpack(x) for x in t['end']] for t in arm['lessons']])
    changed = np.empty_like(actual)
    resolved = []
    for k, nick in enumerate(names):
        owner = []
        for f, query in enumerate(fresh[nick]):
            exact = k if k in inventory and f < 2 else None
            base, normal, lexical, selected = choose(query, text[32*f+nick], exact)
            np.testing.assert_array_equal(normal, actual[k, f])
            if f == 0:
                np.testing.assert_array_equal(base, unpack(row['original'][k]))
            if exact is not None:
                np.testing.assert_array_equal(normal, lexical)
            changed[k, f] = lexical
            owner.append(selected)
        resolved.append(owner)
    # Terminal labels are used only after routing and publishing all answers.
    y = np.asarray(row['tables'])[:, cells(moves)]
    q0, q1 = (qualified(y, p, reg) for p in (actual, changed))
    np.testing.assert_array_equal(q0, q1)
    new_result = {}
    for name, mask in [('all', np.ones_like(reg)), ('registered', reg), ('rejected', ~reg)]:
        new_result[name] = {family:measure(y[mask], actual[mask, j], changed[mask, j])
                            for j, family in enumerate(('T', 'P', 'H'))}
    return dict(seed=seed, book=row['root_hash'], registrations=int(reg.sum()),
                qualified_before=int(q0.sum()), qualified_after=int(q1.sum()), owners=resolved,
                lexical_evidence=len(words), correct_owner=sum(int(reg[k] and a[2] == k)
                                                               for k, a in enumerate(resolved)),
                old_collisions=old_collision, protected=arm['protected'],
                old=old_result, new=new_result)


def pooled(records: list[dict]) -> dict:
    """Equal weight per question, paired bootstrap at student level."""
    n = np.array([v['prompts'] for v in records])
    if n.sum() == 0:
        return dict(prompts=0)
    idx = np.random.default_rng(9381).integers(len(n), size=(10000, len(n)))
    count = n[idx].sum(1)
    def interval(x):
        value = np.asarray(x)*n
        samples = value[idx].sum(1)[count > 0]/count[count > 0]
        return [float(value.sum()/n.sum()), *np.quantile(samples, [.025, .975]).tolist()]
    a = np.array([v['prior'] or 0 for v in records])
    b = np.array([v['routed'] or 0 for v in records])
    result = dict(prompts=int(n.sum()), students=int((n > 0).sum()), rows=sum(v['rows'] for v in records),
                  flips=sum(v['flips'] for v in records), prior=interval(a), routed=interval(b),
                  gain=interval(b-a))
    if 'original' in records[0]:
        result.update(original=interval([v['original'] for v in records]),
                      prior_drift=sum(v['prior_drift'] for v in records),
                      routed_drift=sum(v['routed_drift'] for v in records))
    return result


def main() -> None:
    with gzip.open(ARCHIVE, 'rt') as f:
        data = sorted(json.load(f), key=lambda d:d['seed'])
    if [r['seed'] for r in data] != list(SEEDS):
        raise RuntimeError('Unexpected cohort')
    tag = version()
    event, forms = inputs()
    old, fresh = questions(), new_questions()
    text = corpus()
    with np.load(CACHE, allow_pickle=False) as d:
        np.testing.assert_array_equal(d['text'], text)
    with np.load(ROOT/'.external/factor_questions.npz', allow_pickle=False) as d:
        old_text = {(task, f): d['text'][f*len(old)+j] for f in range(5) for j, task in enumerate(old)}
    rows = []
    for r in data:
        rows.append(one(r, event, forms, old, fresh, text, old_text, tag))
        if r['seed'] % 8 == 0:
            print('Replayed', r['seed'], flush=True)
    old_result = {key:pooled([r['old'][key] for r in rows]) for key in ('HGV', 'H', 'G', 'V')}
    new_result = {mode:{family:pooled([r['new'][mode][family] for r in rows])
                        for family in ('T', 'P', 'H')} for mode in ('all', 'registered', 'rejected')}
    totals = {k:sum(r[k] for r in rows) for k in ('registrations', 'correct_owner', 'protected',
              'qualified_before', 'qualified_after', 'old_collisions')}
    paths = (Path(__file__).resolve(), ARCHIVE, CACHE, ROOT/'mqr/studies/relay_language.py',
             ROOT/'mqr/studies/factor_checkpoint.py', ROOT/'mqr/studies/factor_student.py',
             ROOT/'experiments/factor_online.py', ROOT/'mqr/studies/weave_language.py')
    out = dict(seeds=SEEDS, policy='banks', feature_version=tag,
               hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}, examples=examples(),
               students=rows, old=old_result, new=new_result, totals=totals)
    OUTPUT.write_text(json.dumps(out, allow_nan=False, separators=(',', ':'))+'\n')
    print(totals, old_result['HGV'], new_result)


if __name__ == '__main__':
    main()
