"""Post hoc language interventions on locked students. No fitting on paraphrases."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.bridge_online import CACHE, ROOT, curriculum
from mqr.studies.bridge_board import Drill, labels
from mqr.studies.bridge_student import Language, Student

OUT = ROOT / 'analysis/results'


def score_heads(source: Path) -> dict:
    """Reconcile all 32,768 deployed choices with original full-vocabulary scores."""
    data = json.loads((OUT/'bridge_qwen_scores.json').read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != data['source_sha256']:
        raise ValueError('Native predictions do not correspond to this endpoint')
    with np.load(source, allow_pickle=False) as f:
        action, truth, shift = f['action'], f['truth'], f['shift']
    pair = np.asarray(data['token_ids'])
    native = 1-2*np.asarray(data['native'])
    np.testing.assert_array_equal(action, native)
    with np.load(CACHE, allow_pickle=False) as cache:
        norm = np.linalg.norm(cache['v'])
    exact = np.asarray(data['argmax']) == pair[(truth < 0).astype(int)]
    result = {}
    for phase, name in enumerate(('A', 'B', 'first', 'second', 'all')):
        ids = np.arange(len(truth))//128 % 4 == phase if phase < 4 else np.ones(len(truth), bool)
        result[name] = dict(n=int(ids.sum()), forced=float((native == truth)[ids].mean()),
                            full_top1=float(exact[ids].mean()), correct=int(exact[ids].sum()),
                            mass=float(np.asarray(data['mass'])[ids].mean()),
                            top1_ab=float(np.asarray(data['is_ab'])[ids].mean()),
                            hidden_shift_l2=float(np.abs(shift[ids]/norm).mean()))
    return result


def replay(lm: Language, drill: Drill, seed: int, axis: int,
           batches: list[list[np.ndarray]], panel: np.ndarray) -> dict:
    """Reconstruct the frozen final student. Exchange only one input at a time."""
    schedule = curriculum(seed, axis, 'related')
    student = Student(lm)
    for phase, q in schedule:
        for moves in batches[phase]:
            state = student.state(moves)
            act, _ = student.predict(state, q)
            y = np.where(drill.act(moves, act, q), act, -act)
            student.feedback(state, q, y)
        if phase < 3:
            student.retain(state, q, y, reuse=phase < 2)
    x = student.design(student.state(panel))
    out = []
    for _, q in schedule:
        truth = labels(panel, q)
        def score(cue: int, bias: int) -> float:
            delta = x @ (student.w @ lm.query[cue])
            return float(np.mean(np.where(delta + lm.base[bias] >= 0, 1, -1) == truth))
        out.append(dict(q=q, original=score(q, q), cue_changed=score(q+12, q),
                        bias_changed=score(q, q+12), rewritten=score(q+12, q+12),
                        cue_dot=float(lm.query[q] @ lm.query[q+12]),
                        closest=int((lm.query[:12] @ lm.query[q+12]).argmax())))
    return dict(seed=seed, axis=axis, tasks=out)


def main() -> None:
    scores = score_heads(ROOT/'.external/bridge_native.npz')
    related = {(r['seed'], r['axis']): r for r in json.loads(
        (OUT/'bridge_streams.json').read_text()) if r['arm'] == 'related'}
    rows = []
    lm = Language.load(CACHE)
    for seed in range(5201, 5233):
        drill = Drill(seed)
        for _ in range(8):
            drill.draw()
        panel = np.vstack([drill.draw() for _ in range(8)])
        batches = [[drill.draw() for _ in range(n)] for n in (8, 8, 4, 4)]
        for axis in range(2):
            row = replay(lm, drill, seed, axis, batches, panel)
            for r, orig in zip(row['tasks'], related[seed, axis]['phases']):
                if (r['q'], r['original'], r['rewritten']) != (
                        orig['q'], orig['terminal'], orig['paraphrase']):
                    raise RuntimeError('Reconstruction mismatch')
            rows.append(row)
    outcomes = {}
    for i, name in enumerate(('A', 'B', 'first', 'second')):
        outcomes[name] = {k: float(np.mean([r['tasks'][i][k] for r in rows]))
                          for k in ('original', 'cue_changed', 'bias_changed', 'rewritten', 'cue_dot')}
        if outcomes[name]['original'] != scores[name]['forced']:
            raise RuntimeError('Stored labels disagree with full-vocabulary assessment')
    print(scores)
    print(outcomes)
    (OUT/'bridge_language_audit.json').write_text(json.dumps(
        dict(native=scores, interventions=outcomes, streams=rows), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
