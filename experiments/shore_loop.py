"""E19 causal writeback probe on the E18 mailbox. No connection to the primary cohort."""
from __future__ import annotations

from copy import copy
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from analysis.sail_summary import paired
from experiments.sound_loop import ROOT, SEEDS, Stream, digest
from mqr.studies.jetty_loop import Student, read_mail, transport
from mqr.studies.sail_loop import Transfer

PLAN = ROOT / 'analysis/shore_loop_plan.md'
OUT = ROOT / 'analysis/results/shore_loop.json'


class Mediator(Student):
    """Question reaches the score only through the context of the frozen blocks."""

    def forward(self, text, idx, mail, sender, q, mode: str) -> tuple:
        kind, treatment = mode.split('_')
        if kind not in ('single', 'paired') or treatment not in ('live', 'zero', 'first', 'tone'):
            raise ValueError(mode)
        h = read_mail(mail, sender, self.masses(text)[idx], text.value)
        _, _, inject, write, _ = self.w[idx].unbind(1)
        scale = .08 * text.part.x[0].norm().clamp_min(1.e-8)
        dx = (self.gain[idx].sigmoid() * scale * h)[:, None] * F.normalize(inject)
        a, b = q, q ^ 1
        if treatment == 'first':
            a = b = torch.zeros_like(q)
        if treatment == 'tone':
            a, b = a % 2, b % 2
        if treatment == 'zero' or (treatment == 'first' and kind == 'paired'):
            delta = torch.zeros_like(dx)
        elif kind == 'single':
            delta = text.response(a, dx)
        else:
            pos, neg = text.response(torch.cat([a, b]), dx.repeat(2, 1)).chunk(2)
            delta = (pos - neg) / 2
        score = (transport(delta, 1) * transport(write, 1)).sum(1) / scale
        return score, h, (dx, delta, score)


def changed_context(text):
    """Swap colors for the mediator only. Keep the pulse and all outer readers fixed."""
    edited = copy(text)
    edited.response = lambda q, dx: text.response(q ^ 1, dx)
    return edited


def panel_scores(exams: dict, metric: str) -> dict:
    """Mean over templates within a student before any resampling."""
    return {name: (np.mean([v[metric] for v in p], 0) if isinstance(p, list)
                   else np.asarray(p[metric])) for name, p in exams.items()}


def summarize(arms: dict) -> dict:
    out = {}
    for metric in ('route', 'hit'):
        scores = {k: panel_scores(v, metric) for k, v in arms.items()}
        pairs = [('adaptive', t) for t in ('swap', 'cut', 'direct', 'fixed')]
        for k in ('single', 'paired'):
            pairs.extend((k, t) for t in (k + '_first', k + '_zero', k + '_tone',
                                          'direct', 'adaptive'))
        pairs.append(('paired', 'single'))
        out[metric] = dict(
            means={k: {n: arr.mean() for n, arr in a.items()} for k, a in scores.items()},
            templates={k: [np.mean(row[metric]) for row in a['extra']] for k, a in arms.items()},
            effects={f'{k}-{t}': {n: paired(arr - scores[t][n]) for n, arr in scores[k].items()}
                     for k, t in pairs})
    return out


def restricted(stream: Stream, kind: str) -> tuple:
    stream.text = stream.centered
    stream.student = Mediator(list(stream.seeds), stream.text.heading.shape[-1]).to(stream.device)
    stream.opt = Transfer(stream.student, 'skill')
    rows = []
    start = perf_counter()
    for i in range(64):
        if i and i % 16 == 0:
            stream.opt.seal()
        rows.append(stream.transact(kind + '_live', i))
    wall = perf_counter() - start
    exams = {(kind if t == 'live' else kind + '_' + t): stream.exams(kind + '_' + t)
             for t in ('live', 'tone', 'first', 'zero')}
    return exams, dict(rows=rows, seconds=wall)


def audit(out: dict) -> dict:
    """Compare JSON values, including in-memory tuples against persisted arrays."""
    prior = json.loads((ROOT / 'analysis/results/sound_loop.json').read_text())
    arms = out['arms']
    checks = {k: arms[k] == prior['runs'][k]['exams'] for k in ('adaptive', 'fixed', 'direct')}
    checks['streams'] = json.loads(json.dumps(out['meta']['streams'])) == prior['meta']['streams']
    out['replay'] = checks
    out['changed_routes'] = {}
    for mode in ('swap', 'cut'):
        n = 0
        for orig, alt in zip(arms['adaptive']['extra'], arms[mode]['extra'], strict=True):
            for a, b in zip(orig['decisions'], alt['decisions'], strict=True):
                n += (int(a, 16) ^ int(b, 16)).bit_count()
        out['changed_routes'][mode] = n
    return out


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.cuda.set_per_process_memory_fraction(.62)
    stream = Stream(SEEDS, 'cuda', 2)
    arms, runs = {}, {}
    for key in ('adaptive', 'fixed', 'direct'):
        r = stream.evaluate(key)
        runs[key] = {k: r[k] for k in ('rows', 'seconds')}
        arms[key] = r['exams']
        if key == 'adaptive':
            arms['cut'] = r['cut']
            stream.text = changed_context(stream.centered)
            arms['swap'] = stream.exams('live')
    for key in ('single', 'paired'):
        more, runs[key] = restricted(stream, key)
        arms.update(more)
        print(key, runs[key]['seconds'], panel_scores(arms[key], 'hit')['extra'].mean(), flush=True)
    for k, r in runs.items():
        r['perturbed_tokens_per_student'] = dict(adaptive=2, fixed=2, direct=0,
                                                 single=2, paired=4)[k] * len(r['rows'])
    out = dict(plan=digest(PLAN.read_bytes()), meta=stream.meta,
               runs=runs, arms=arms, summary=summarize(arms),
               peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    OUT.write_text(json.dumps(audit(out), separators=(',', ':'), allow_nan=False) + '\n')
    print('replay', out['replay'], flush=True)


if __name__ == '__main__':
    main()
