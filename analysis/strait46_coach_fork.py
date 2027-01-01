"""One pre-specified, post-hoc fork of the failed eighth rehearsal lesson."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analysis import strait46_coach_audit as audit
from analysis import strait46_coach_check as script
from experiments import strait46_coach as live
from experiments.estuary38_coach import check, packed
from mqr.studies.strait46_student import L, R, Student, probability


OUT = script.OUT.with_name('strait46_coach_fork.json')
PLAN = Path(__file__).with_name('strait46_coach_fork_plan.md')
INDEX = 7


def disagreement(delta: np.ndarray, first: np.ndarray, priors: np.ndarray,
                 region: np.ndarray) -> tuple:
    """Return pair index and [2,120] predictive probabilities for the two historical priors."""
    check(priors.shape == (2, 3) and region.shape == (3,) and first.shape == (9,)
          and delta.shape == (120, 9), 'incompatible hypotheses')
    mass = .5*np.tile((priors[:, :, None]*region).reshape(2, 9), 2)*probability(first)
    posterior = mass/mass.sum(1, keepdims=True)
    predicted = posterior@probability(delta).T
    gap = np.abs(predicted[0]-predicted[1])
    return int(gap.round(10).argmax()), predicted


class Contrast(Student):
    """Replace one query only. Do not give the selector a course label or a true answer."""

    def choose(self, x: np.ndarray, pts: list, review: int | None = None) -> tuple:
        if (review is not None or len(self.aliases) != INDEX or self.count != 1
                or len(self.cards) != 1):
            return super().choose(x, pts, review)
        original, _, buy, _ = super().choose(x, pts)
        check(buy and not hasattr(self, 'probe'), 'invalid fork')
        delta = x[R]-x[L]
        k, estimates = disagreement(delta, self.cards[0], self.options(self.active[0])[:2], self.zone)
        a, b = int(L[k]), int(R[k])
        utility = float(delta[k]@self.p)
        action = int(utility > 1.e-12 or (abs(utility) <= 1.e-12 and pts[b] < pts[a]))
        old = int(np.flatnonzero((L == original[0]) & (R == original[1]))[0])
        self.probe = dict(points=pts, original=old, chosen=k, probabilities=estimates.tolist())
        return [a, b], action, True, float(abs(estimates[0, k]-estimates[1, k]))


def snapshot() -> dict:
    """Pin the script, old records and criterion before a fresh reply is obtained."""
    files = (Path(__file__), PLAN, script.OUT, Path(script.__file__), audit.OUT,
             Path(audit.__file__), audit.panel.OUT, audit.panel.ARCHIVE)
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in files}


def run(path: Path, old: dict, cached: dict | None, engine) -> dict:
    """Never replay a different question with the original second answer."""
    journal = old['journal']
    original = journal['events'][INDEX]
    room = live.Room(path, new=True, seed=script.SEED)
    check(room.data['contract'] == journal['contract'], 'different classroom code')
    room.student = Contrast(live.POLICY)
    check(room.resume(), 'classroom initialization')
    for i, event in enumerate(journal['events'][:INDEX]):
        def accepted(_):
            d = script.committed(room)
            row = event['rows'][d['turn']]
            check(packed(row['decision']) == packed(d) and row['bit'] in (0, 1), 'different prefix')
            return str(1+row['bit'])
        check(script.teach(room, i, old['language']['scores'], accepted), 'interrupted prefix')
        check(packed(room.events[i]) == packed(event), 'prefix did not reload')
    stable = np.stack([room.student.recall(j) for j in range(INDEX)])
    bought = []

    def reply(_):
        d = script.committed(room)
        k = d['turn']
        if k == 0:
            previous = original['rows'][0]
            check(packed(d) == packed(previous['decision']), 'first action differs')
            return str(1+previous['bit'])
        check(k == len(bought)+1 and k < 4, 'unplanned teacher call')
        if k == 1:
            check(d['prefix'] == original['rows'][1]['decision']['prefix'], 'different board')
        if cached is None:
            bit = script.answer(engine, INDEX, d)
        else:
            receipt = cached['event']['rows'][k]
            check(packed(receipt['decision']) == packed(d), 'wrong replay decision')
            bit = str(1+receipt['bit'])
        check(bit in ('1', '2'), 'missing teacher receipt')
        bought.append(bit)
        return bit

    check(script.teach(room, INDEX, old['language']['scores'], reply), 'interrupted fork')
    event = room.events[-1]
    check(event['end']['bill']['updates'] == 1+len(bought), 'invalid charge')
    check(event['end']['history'][-2:] == [100, 100], 'no double pass')
    drift = float(np.abs(stable-np.stack([room.student.recall(j) for j in range(INDEX)])).max())
    check(drift < 1.e-10, 'changed old lesson')
    return dict(event=event, probe=room.student.probe, new_replies=len(bought),
                new_calls=(1+int(script.STUDY[INDEX][2][0] != 0))*len(bought), drift=drift)


def grade(original: dict, fork: dict) -> dict:
    """Compare pre-specified endpoints only after the student has sealed the experiment."""
    true = script.STUDY[INDEX][2]
    cases = audit.panel.cases()
    board = audit.env.GoBoard(10)
    for move in fork['event']['end']['history']:
        if len(board.move_history) in range(8, 49, 4):
            check(audit.previous.canonical(board) not in cases[-1], 'evaluation overlap')
        board.play(move)
    check(board.game_over, 'incomplete test game')

    def summary(event):
        posts = np.stack([r['step']['post'] for r in event['rows'] if r['step']])
        counts = audit.exam(posts[:, None], true, cases)
        return dict(counts=counts[:, 0].tolist(), guess=script.decisions(posts[-1]),
                    route=event['closure']['route'], bill=event['end']['bill'],
                    second=event['rows'][1]['decision']['pair'])

    old, new = summary(original), summary(fork['event'])
    solo = np.eye(18)[9*int(true[2]<0)+3*true[0]+true[1]]
    single = int(audit.exam(solo[None, None], true, cases)[0, 0])
    gate = dict(changed=old['second'] != new['second'],
                budget=new['bill']['replies'] <= old['bill']['replies'],
                time=new['guess'][0] == true[0],
                higher=new['counts'][-1] > old['counts'][-1],
                passed=new['counts'][-1] >= 34560)
    return dict(old=old, new=new, given_truth=single, criteria=gate, success=all(gate.values()))


def main() -> None:
    cli = argparse.ArgumentParser(description='One saved fork, with one re-used receipt')
    cli.add_argument('--replay', action='store_true')
    args = cli.parse_args()
    inputs = snapshot()
    old = json.loads(script.OUT.read_bytes())
    check(old['script'] == script.metadata(), 'different original script')
    saved = None
    if OUT.exists() or args.replay:
        saved = json.loads(OUT.read_bytes())
        check(saved['inputs'] == inputs, 'changed sources')
    elif old['teacher'] != audit.env.lock():
        raise ValueError('teacher differs')
    with TemporaryDirectory(prefix='strait46-fork-') as directory:
        with (nullcontext() if saved else script.referee()) as engine:
            trial = run(Path(directory)/'fork.json', old, saved, engine)
    result = grade(old['journal']['events'][INDEX], trial)
    check(snapshot() == inputs, 'inputs changed')
    payload = dict(inputs=inputs, **trial, summary=result)
    if saved is None:
        with OUT.open('x') as f:
            json.dump(payload, f, indent=1, allow_nan=False)
    else:
        check(packed(payload) == packed(saved), 'different replay')
    print(result)


if __name__ == '__main__':
    main()
