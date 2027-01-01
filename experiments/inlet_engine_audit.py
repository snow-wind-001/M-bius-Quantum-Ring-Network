"""E23. Post-hoc simplified tree control, only previously purchased clarification bits."""
from __future__ import annotations

import json
import random

import numpy as np

from experiments.inlet_engine import (
    BUDGET, DATA, LOG, MARGINS, QUESTIONS, ROOT, SEEDS, STRATA, Student, checked,
    digest, environment, margin, menu, prior, task,
)
from experiments.inlet_engine_score import draws, exams, exceptions, group
from mqr.studies.inlet_engine import PHRASES

PLAN = ROOT / 'analysis/inlet_engine_audit_plan.md'
LOCK = 'ab7a3772b2568e18e7f57dfbabb71a5260ae6100603cf9860d18592e8833ca20'
OUTPUT = DATA / 'inlet_engine_audit.json'


class Relay(Student):
    """Fixed MAP signs from a tree of paid lessons. Stores no population of hypotheses."""
    def __init__(self):
        super().__init__('table')
        self.edges = []
        self.lookup = {}
        # The shared implementation allocates a table-mode placeholder q.
        # Its contents do not participate in relay inference.

    def begin(self, user: int, phrase: int, margins: np.ndarray, trusted: bool) -> float:
        super().begin(user, phrase, margins, trusted)
        if self.revisit or trusted:
            return self.p
        if not self.lookup:
            for a, b, sign in self.edges:
                if not self.lookup:
                    self.lookup[a] = 1.
                if a in self.lookup:
                    self.lookup[b] = self.lookup[a]*sign
                else:
                    self.lookup[a] = self.lookup[b]*sign
        if phrase+4 in self.lookup:
            prediction = self.lookup[user]*self.lookup[phrase+4]
            self.prior = .5+.375*prediction
            self.p = self.prior
        return self.p

    def finish(self) -> float:
        if len(self.edges) < 7:
            u, w = divmod(self.key, PHRASES)
            self.edges.append((u, 4+w, 1. if self.p >= .5 else -1.))
        return super().finish()


def replay(seed: int, rows: dict, model: tuple, raw: dict) -> tuple:
    instances = {(d, a): Relay() if a == 'relay' else Student(a)
                 for d in ('normal', 'one') for a in ('relay', 'graph', 'table')}
    out = {k: [] for k in instances}
    diagnostic = dict(before_near_ties=0, after_near_ties=0, first_exam_shift=0., end_exam_shift=0.)
    for phase, c in enumerate(environment(seed)):
        p = {k:[s.begin(c.speaker, c.phrase, margin(c, raw), phase < 7)]
             for k, s in instances.items()}
        actual = {k:[] for k in instances}
        all_paid = rows['full'][phase]
        for j in range(BUDGET):
            key = 10000*seed + 100*phase + j
            b, pairs, votes, slot = task(key, 9, model)
            choices = {}
            for k, s in instances.items():
                if k[0] == 'one' and phase < 7 and j > 0:
                    s.stopped = True
                a, paid, probe, answer = s.offer(votes, slot)
                checked(probe == all_paid['questions'][j], 'different probe')
                game = b.copy()
                game.play(pairs[0][a])
                game.play(menu(game, random.Random(key+900000), 1)[0])
                game.play(100)
                game.play(100)
                checked(game.game_over, 'open episode')
                choices[k] = (a, paid, answer)
            # Evaluation of actual moves and teacher responses occurs after choices are fixed.
            outcome = all_paid['actions'][j] ^ int(not all_paid['success'][j])
            for k, s in instances.items():
                a, paid, answer = choices[k]
                if paid:
                    checked(all_paid['paid'][j], 'unobserved clarification')
                    # Original full-pay action on the probe reconstructed from its *pre-update* p.
                    z = float(np.clip(votes[probe], .02, .98))
                    likelihood = .5+(1-2*slot)*(2.*all_paid['p'][j]-1.)*(z-.5)
                    prior_answer = int(likelihood > .5)
                    label = prior_answer ^ int(not all_paid['verdicts'][j])
                    s.settle(bool(answer == label))
                    p[k].append(s.p)
                else:
                    s.settle(None)
                actual[k].append(int(a == outcome))
        for k, s in instances.items():
            live = actual[k]
            if k[0] == 'normal' and k[1] in ('graph', 'table'):
                original = rows[k[1]][phase]
                checked(p[k] == original['p'] and live == original['success'], 'historical divergence')
            if k == ('normal', 'graph'):
                for name, val in [('before', p[k][0]), ('after', p[k][-1])]:
                    if 0. < abs(val-.5) <= 1.e-12:
                        diagnostic[name+'_near_ties'] += 1
                        index = 'first_exam_shift' if name == 'before' else 'end_exam_shift'
                        diagnostic[index] -= np.sign(val-.5)*(1-2*c.orientations[0])
            curve = (1-2*c.orientations[0])*(2.*np.array(p[k]+[p[k][-1]]*(BUDGET-s.paid))-1.)
            step = s.finish()
            out[k].append(dict(curve=curve, final=curve[-1], begin=curve[0], state_step=step,
                               high=int(abs(curve[-1]) >= .96), bad=int(curve[-1] <= -.96),
                               paid=s.paid, first=live[0], online=np.mean(live)))
    return out, diagnostic


def main() -> None:
    checked(digest(PLAN) == LOCK, 'protocol')
    model, h = prior()
    record = json.loads(LOG.read_text())
    checked(h == record['proxy'], 'spatial model')
    raw = json.loads(MARGINS.read_text())['margins']
    all_data, diagnostics = [], []
    for seed in SEEDS:
        rows = record['students'][str(seed)]['arms'][STRATA[0]]
        x, diag = replay(seed, rows, model, raw)
        all_data.append(x)
        diagnostics.append(diag)
    exam, _ = exams(model, record['exams'], set())
    rng = np.random.default_rng(23892)
    sw = draws(rng, len(SEEDS))
    tw = draws(rng, QUESTIONS)
    mask = np.zeros((len(SEEDS), 19), bool)
    mask[:, 7:15] = True
    rare = np.zeros_like(mask)
    rare[:, 7:15] = [exceptions(environment(s)) for s in SEEDS]
    result = dict(plan=LOCK, source=digest(LOG), engine_calls=0)
    for level in ('normal', 'one'):
        arms = {}
        for a in ('graph', 'table', 'relay'):
            runs = [d[level, a] for d in all_data]
            arms[a] = {k: np.array([[r[k] for r in user] for user in runs]) for k in runs[0][0]}
        result[level] = {name:group(arms, subset, exam, sw, tw)
                         for name, subset in [('novel', mask), ('all', np.ones_like(mask)),
                                              ('exception', rare)]}
        for k, v in result[level]['novel'].items():
            print(level, k, v['scores']['paid'][0], v['scores']['first'][0],
                  v['scores']['online'][0], v['scores']['final_exam'][0], v['graph_minus']['final_exam'])
    result['ties'] = {k:sum(x[k] for x in diagnostics) for k in diagnostics[0]}
    for k in ('first_exam_shift', 'end_exam_shift'):
        result['ties'][k] *= exam[0].mean() / (len(SEEDS)*19)
    OUTPUT.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
