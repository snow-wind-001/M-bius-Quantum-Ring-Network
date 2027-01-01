"""Resume one real student, teach a missing combination and verify the saved continuation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.orbit_arena import draw
from experiments.orbit_coach import Live
from experiments.orbit_online import ROOT, DATA
from mqr.studies.orbit_checkpoint import restore

PROMPTS = (
    'Do the early moves by Black and White satisfy the Ember rule?',
    'Apply the Ember rule to the opening play. Do the placements by Black and White pass this test?',
    'Look back at how White and Black played in the opening. Would the Ember rule accept those moves?',
)


def run(output: Path) -> dict:
    """Use the first cohort member. Its missing AB product is checked before instruction."""
    path = DATA/'orbit_9301.e10'
    previous = json.loads((DATA/'orbit_9301.json').read_text())
    if any(set(rule) == {0, 4} for rule, pol in previous['rules']):
        raise ValueError('Held combination was used')
    live = Live(DATA/'weave_banks_9301.e9', path, output, 'cuda')

    def ask(ep, j: int, teach: bool = False) -> tuple:
        status = live.handle(dict(op='observe', histories=ep.moves.tolist(), teach=teach))
        reply = live.handle(dict(op='ask', question=PROMPTS[j]))
        action = np.where(np.array(reply['answer']) == 'A', 1, -1)
        labels = ep.truth[:, 0, 0]*ep.truth[:, 1, 0]
        return status, reply, action, labels

    def exam() -> list:
        out = []
        for k in range(3):
            forced = native = 0
            for i in range(8):
                info, reply, a, y = ask(draw(1040100+i, 30), k)
                forced += int((a == y).sum())
                native += int((np.array(reply['top_token']) == np.where(y > 0, *live.ids)).sum())
            out.append(dict(correct=forced, top=native, n=128, memory=info, read=reply['read']))
        return out

    start = live.handle(dict(op='status'))
    before = exam()
    live.handle(dict(op='begin'))
    trace = []
    for j in range(12):
        ep = draw(1040200+j, j % 6*2)
        info, reply, a, y = ask(ep, int(j >= 8), True)
        ep.play(a)
        branch, added = ep.reply()
        ep.finish(np.ones(16, dtype=int))
        mask = np.isin(np.arange(16), reply['requested'])
        correct = ep.feedback(y, mask)
        rec = live.handle(dict(op='feedback', commitment=reply['commitment'], correct=correct))
        trace.append(dict(memory=info, answers=a.tolist(), requested=reply['requested'],
                          correct=correct, next=rec))
    pending = exam()
    if pending != before:
        raise ArithmeticError('Serving model changed before publication')
    result = live.handle(dict(op='publish'))
    after = exam()
    coach = live.coach
    replica = restore(output.read_bytes(), coach.student.source, coach.source_id, coach.encoder)
    if not np.array_equal(replica.w, coach.student.w):
        raise ArithmeticError('Different deployed weights after recovery')
    return dict(source=hashlib.sha256(path.read_bytes()).hexdigest(), start=start, before=before,
                unpublished=pending, prompts=PROMPTS, trace=trace, end=result, after=after,
                prior_bindings=len(replica.codes)-int(result['decision']['code'] != 0),
                binding_error=replica.check())


if __name__ == '__main__':
    torch.set_num_threads(2)
    with TemporaryDirectory(dir=DATA) as tmp:
        dest = Path(tmp)/'ember.e10'
        report = run(dest)
        permanent = DATA/'orbit_ember.e10'
        if not permanent.exists():
            permanent.hardlink_to(dest)
        if permanent.read_bytes() != dest.read_bytes():
            raise ValueError('Different previous live state. Refusing to overwrite it')
    (ROOT/'analysis/results/orbit_live.json').write_text(json.dumps(report, allow_nan=False))
    print(report['before'], report['after'], report['end']['decision']['action'])
