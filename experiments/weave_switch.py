"""Fresh E8 students, two interleaved latent relations and an unannounced return."""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

from experiments.weave_online import DATA, inputs, load, version, TEST_LAGS, Arena, cells, panel
from experiments.weave_online import questions, old_test, outcomes, sign, run
from experiments.weave_arena import syllabus, _matching, _classes, _draw, _rng
from mqr.studies.weave_switch import Library, POLICIES, SwitchLesson


def schedule(seed: int) -> tuple:
    p, all_first, names = syllabus(seed)
    a = all_first[:20]
    b_pair = _matching(_rng(seed, 4), a)
    pool = _classes(b_pair)
    first = a*a[:, :1]
    repeated = (pool[:, None, :] == first[None, :, :]).all(axis=2).any(axis=1)
    b = _draw(seed, 5, pool[~repeated], 12)
    rules = np.vstack((a[:12], b[:8], a[12:], b[8:]))
    if len(np.unique(rules*rules[:, :1], axis=0)) != 32:
        raise ArithmeticError('Repeated task')
    remaining = sorted(set(range(32))-set(names))
    names += np.random.default_rng([seed, 941]).permutation(remaining).tolist()
    return p, b_pair, rules, names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    s = parser.parse_args().seed
    if s not in range(9301,9333):
        raise ValueError('Use supplementary cohort only')
    event, forms = inputs()
    raw = (DATA/f'factor_student_{s}.bin').read_bytes()
    book = load(raw, version())
    prev = json.loads((DATA/f'weave_prefix_{s}.json').read_text())
    arena = Arena(s,event)
    for _ in range(48):
        arena.source.draw()
    for batch in prev['prefixes']:
        for rows in batch:
            if not np.array_equal(rows, arena.source.draw()):
                raise ValueError('Wrong prefix')
    p, sw, y, names = schedule(s)
    process, final = (panel(arena, TEST_LAGS) for _ in range(2))
    tasks = [[arena.draw(n) for n in (2,6,10,6,2,10)] for _ in names]
    data = p, sw, y, names, process, final, tasks
    st = Library(book, 'cover', s)
    gate = book.base.search.selected
    # Use the actual E8 path here, including for unregistered prompts.
    before = old_test(st, final, forms, s)
    from experiments.factor_online import questions as previous
    old = previous()
    before['novel'] = [[spec,i,outcomes(sign(book.score(final[1][gate],old[tuple(spec)][i])))]
                       for spec,i,_ in before['novel']]
    lookup = questions()
    cues = [lookup[n] for n in names]
    obj = dict(seed=s, root_hash=hashlib.sha256(raw).hexdigest(), gate=gate,
               base_paid=book.base.paid+book.base.follow_paid+book.paid,
               names=names, pairs=p.tolist(), shifted=sw.tolist(), tables=y.tolist(),
               process=cells(process[0]).tolist(), final=cells(final[0]).tolist(),
               process_prefixes=process[0].tolist(), final_prefixes=final[0].tolist(),
               process_pred=st.indices(process[1][gate]).tolist(), final_pred=st.indices(final[1][gate]).tolist(),
               original=[outcomes(sign(book.score(final[1][gate], t[0]))) for t in cues],
               bias=[[q.bias for q in group] for group in cues], before=before,
               prefixes=[[ep.moves[:, :4].tolist() for ep in batch] for batch in tasks], results=[])
    for policy in POLICIES:
        memory = Library(book, policy, s)
        runlog, _ = run(memory, data, event, forms, cues, before, SwitchLesson, s)
        runlog['mode'] = policy
        obj['results'].append(runlog)
        print(s, policy, memory.paid, len(memory.c)//2,len(memory.banks),flush=True)
    dest = DATA/f'weave_switch_{s}.json'
    dest.write_text(json.dumps(obj, separators=(',',':'), allow_nan=False))


if __name__ == '__main__':
    main()
