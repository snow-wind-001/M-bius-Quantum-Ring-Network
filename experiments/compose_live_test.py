"""Exercise the same JSONL teacher interface available to a local outside client."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from experiments.compose_coach import ROOT, version
from mqr.studies.compose_arena import Arena, Turn, answers
from mqr.studies.compose_coach import resume
from experiments.compose_online import inputs

QUESTION = 'Did Black put the first black stone anywhere in the lower five rows?'
OLD = "Was Black's first move in the upper half of the board?"


def profile() -> dict:
    seed = 7911
    arena = Arena(seed, inputs()[0])
    exam = [arena.draw(n) for n in (2, 6, 10, 14, 18, 22, 26, 30)]
    original = ROOT/'.external/compose_student_7501.bin'
    before = hashlib.sha256(original.read_bytes()).hexdigest()
    with TemporaryDirectory() as temp:
        # Keep separately generated test files private. Never replace a user's live checkpoint.
        from pathlib import Path
        target = Path(temp)/'lesson.e7'
        proc = subprocess.Popen([sys.executable, '-B', '-m', 'experiments.compose_coach',
                                 '--checkpoint', str(original), '--output', str(target)], cwd=ROOT,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        def exchange(**msg):
            proc.stdin.write(json.dumps(msg)+'\n')
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            if 'error' in resp:
                raise RuntimeError(resp)
            return resp
        def evaluate():
            report = []
            for rule, q in [(0, OLD), (4, QUESTION)]:
                correct, native = 0, 0
                for ep in exam:
                    r = exchange(op='predict', histories=ep.moves.tolist(), question=q)
                    y = answers(ep.moves, rule)
                    correct += int(np.sum(np.where(np.array(r['answer'])=='A', 1, -1) == y))
                    native += int(np.sum(np.array(r['top_token']) == np.where(y==1, 362, 425)))
                report.append([correct, native])
            return report
        try:
            initial = evaluate()
            exchange(op='begin')
            events = []
            for lag in (2, 6, 10, 6):
                ep = arena.draw(lag)
                turn = Turn(ep)
                act = exchange(op='act', histories=ep.moves.tolist(), question=QUESTION)
                signs = np.where(np.array(act['answer'])=='A', 1, -1)
                turn.play(signs)
                mask = np.isin(np.arange(16), act['requested'])
                y, _ = turn.feedback(4, mask)
                reward = (signs[mask] == y[mask]).tolist()
                reply = exchange(op='feedback', correct=reward)
                if turn.paid != reply['paid']:
                    raise ValueError('Inconsistent payment')
                events.append(dict(action=act, correct=reward, update=reply))
            publication = exchange(op='publish')
            final = evaluate()
        finally:
            proc.stdin.close()
            proc.wait(timeout=90)
        if proc.returncode != 0 or hashlib.sha256(original.read_bytes()).hexdigest() != before:
            raise RuntimeError('Failed live run or changed source')
        model = resume(target.read_bytes(), version())
        if model.check() < -1e-8 or model.paid+model.follow_paid != publication['total']:
            raise ValueError('Restored checkpoint failed revalidation')
        return dict(seed=seed, model_sha=before, question=QUESTION, before=initial,
                    after=final, events=events, publish=publication, restored_minimum=model.check(),
                    output_sha=hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    result = profile()
    (ROOT/'analysis/results/compose_live.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result['before'], result['after'], result['publish'])
