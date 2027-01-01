"""An external process teaches two previously unused Boolean operations through rewards."""
from __future__ import annotations

import hashlib
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from experiments.factor_arena import targets
from experiments.factor_online import Arena, ROOT, inputs, version, TEST_LAGS, syllabus
from mqr.studies.factor_checkpoint import load
from mqr.studies.factor_language import bodies

TASKS = [
    ((0, 3, 7),
     'Is it false that Black opened in the upper half and White opened in the right half?',
     'Did at least one of these events fail to happen? Black began in the top half. White began on the right.'),
    ((2, 1, 1),
     'Is it true that neither Black started on the right nor White started in the top half?',
     'Did both of these conditions fail? Black played first in the right half. White played first in the upper half.'),
]


def profile(save: Path | None = None) -> dict:
    if save is not None and (save.suffix != '.e8' or save.exists() or save.is_symlink()):
        raise ValueError('Choose a new .e8 output file')
    source = ROOT/'.external/factor_student_8101.bin'
    tag = version()
    raw = source.read_bytes()
    original = load(raw, tag)
    if set(original.p[original.ids, 2].tolist()) & {1, 7}:
        raise RuntimeError('Operations previously registered')
    arena = Arena(8501, inputs()[0])
    exam = [arena.draw(lag) for lag in TEST_LAGS]
    batches = [[arena.draw(lag) for lag in (2,6,10,6)] for _ in TASKS]
    old = json.loads((ROOT/'.external/factor_main_8101.json').read_text())['results'][0]['lessons']
    earlier = {tuple(sorted(row)) for d in json.loads(
        (ROOT/'.external/factor_main_8101.json').read_text())['prefixes'] for t in d for row in t}
    if any(tuple(sorted(row[:4])) in earlier for ep in exam+sum(batches, []) for row in ep.moves):
        raise RuntimeError('Overlapping old layout')
    seen = [s for s,entry in zip(syllabus(8101)[1],old) if entry['decision']['action'] == 'add']
    problems = [(s, bodies(f, *s)) for s in seen for f in ('T','P')]
    extra = [(s, text) for s, a, b in TASKS for text in (a,b)]
    records = []
    with TemporaryDirectory() as d:
        dest = Path(d)/'learned.e8'
        proc = subprocess.Popen([sys.executable, '-B', '-m', 'experiments.factor_coach', '--checkpoint',
                                 str(source), '--output', str(dest), '--capacity', '24',
                                 '--device', 'cuda'], cwd=ROOT, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True)
        def call(op, **params):
            proc.stdin.write(json.dumps(dict(op=op,**params))+'\n')
            proc.stdin.flush()
            result = json.loads(proc.stdout.readline())
            if 'error' in result:
                raise RuntimeError(result)
            return result

        def examine():
            rows = []
            for spec, text in problems+extra:
                choices, tokens, goal = [], [], []
                for ep in exam:
                    r = call('predict', question=text, histories=ep.moves.tolist())
                    choices += [1 if a == 'A' else -1 for a in r['answer']]
                    tokens += r['top_token']
                    goal.extend(targets(ep.moves, spec).tolist())
                y, a, tok = np.array(goal), np.array(choices), np.array(tokens)
                correct = np.stack([a == y, tok == np.where(y > 0,362,425)])
                ba = .5*(correct[:,y==1].mean(1)+correct[:,y==-1].mean(1))
                rows.append(dict(spec=spec, question=text,
                                 actions=np.packbits(a>0).tobytes().hex(), top=tok.tolist(),
                                 hits=correct.sum(1).tolist(), balanced=ba.tolist()))
            return rows
        try:
            start = call('status')
            before = examine()
            for (spec, first, alt), eps in zip(TASKS, batches):
                lesson = dict(begin=call('begin'), windows=[])
                for j, ep in enumerate(eps):
                    question = first if j < 3 else alt
                    result = call('act', histories=ep.moves.tolist(), question=question)
                    signs = np.where(np.array(result['answer']) == 'A', 1, -1)
                    played = ep.commit(signs)
                    if any(b.move_history[-1] != p for b,p in zip(played, result['point'])):
                        raise RuntimeError('Actual committed point')
                    idx = np.array(result['requested'],dtype=int)
                    rewards = (signs[idx] == targets(ep.moves[idx], spec)).tolist()
                    receipt = call('feedback', correct=rewards)
                    if receipt['paid'] != len(idx):
                        raise ArithmeticError('Price changed')
                    lesson['windows'].append(dict(question=question, action=result, reward=rewards,
                                                  receipt=receipt, histories=ep.moves.tolist()))
                lesson['release'] = call('publish')
                records.append(lesson)
            after = examine()
            end = call('status')
        finally:
            proc.stdin.close()
            proc.wait(timeout=100)
        if proc.returncode or source.read_bytes() != raw:
            raise RuntimeError('Child failed or modified source')
        restored = load(dest.read_bytes(), tag)
        drift = restored.check()
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        old_changed = sum(x['actions'] != y['actions'] for x,y in zip(before[:-4],after[:-4]))
        if save is not None:
            with save.open('xb') as f:
                f.write(dest.read_bytes())
        return dict(start=start, end=end, seed=8501, original=hashlib.sha256(raw).hexdigest(),
                    digest=digest, old_changed=old_changed, old_prompts=len(problems),
                    exams=[ep.moves.tolist() for ep in exam], drift=drift, records=records,
                    before=before, after=after)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', type=Path, help='Optionally keep a new verified student')
    start = perf_counter()
    result = profile(parser.parse_args().save)
    print(result['old_changed'], result['end'], [r['hits'] for r in result['before'][-4:]],
          [r['hits'] for r in result['after'][-4:]], perf_counter()-start)
    (ROOT/'analysis/results/factor_live.json').write_text(json.dumps(result, ensure_ascii=False)+'\n')
