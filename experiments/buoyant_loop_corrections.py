"""E27B. Factorial curriculum and free-running native tokens; full forward for every decision."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from experiments.buoyant_loop_lora import Engine, Example, boot
from experiments.buoyant_loop_train import consolidate, describe
from mqr.studies.buoyant_loop import Card, paid, cards, synthetic, copy_teacher, paired_policy
from mqr.studies.buoyant_loop_corrections import PLAN, OUT, curriculum, more, signature

ARMS = ('random_once', 'paired_once', 'random_trace', 'paired_trace', 'table_trace')


def teaching_record(e: Engine, row: Card, teacher: torch.Tensor | None) -> Example:
    """Only past teacher predictions enter the prompt at a supervised token."""
    if teacher is None:
        return e.record(row)
    parts = row.chunks()
    ids = e.token(parts[0])
    ends = []
    for i, segment in enumerate(parts[1:]):
        ids.extend(e.token(segment))
        ends.append(len(ids) - 1)
        if i + 1 < len(row.events):
            ids.append(e.answers[int(teacher[i].argmax())])
    return Example(ids, ends)


@torch.no_grad()
def free_run(e: Engine, rows: list[Card], trace: bool) -> dict:
    """Complete raw histories with the model's own previous token. No answer bank."""
    start = perf_counter()
    calls = tokens = 0
    parts = [[e.token(seg) for seg in row.chunks()] for row in rows]
    ids = [r[0].copy() for r in parts]
    output = [[] for _ in rows]
    for t in range(1, 9) if trace else (1,):
        active = []
        for i, seq in enumerate(parts):
            if t < len(seq):
                if trace:
                    ids[i].extend(seq[t])
                else:
                    for s in seq[1:]:
                        ids[i].extend(s)
                active.append(i)
        active.sort(key=lambda i: len(ids[i]))
        for pos in range(0, len(active), 24):
            indices = active[pos : pos + 24]
            batch = [Example(ids[i], [len(ids[i]) - 1]) for i in indices]
            tokens += sum(len(r.ids) for r in batch)
            calls += len(indices)
            pred = e.final(batch, full=True).argmax(-1).tolist()
            for i, c in zip(indices, pred, strict=True):
                output[i].append(c)
                ids[i].append(c)
    hit = [result[-1] == e.answers[r.label] for r, result in zip(rows, output, strict=True)]
    valid = [all(c in e.answers for c in result) for result in output]
    return dict(
        output=output,
        hits=hit,
        tokens=tokens,
        calls=calls,
        seconds=perf_counter() - start,
        valid=float(np.mean(valid)),
    )


def compact(hit: np.ndarray) -> dict:
    blocks = hit[128:].reshape(3, 16, 4).all(-1)
    return dict(
        natural=float(hit[:128].mean()),
        quartet=float(blocks.mean()),
        **{f'q{2**(i+1)}': float(row.mean()) for i, row in enumerate(blocks)},
    )


def make_exam(model: Engine) -> dict:
    subset = [i * 256 + j for i in range(4) for j in range(32)]
    subset.extend(1024 + i * 512 + j for i in range(3) for j in range(64))
    return dict(
        paid=model.cardsets['paid'],
        old=model.cardsets['old'],
        fresh=model.cardsets['fresh'],
        sealed=more(),
        exam=[model.cardsets['exam'][i] for i in subset],
    )


def run(model: Engine) -> dict:
    if signature() != 'e8beaefefbaaabc48d499da07f1861e8b42dd8d405d1810b1c6238321034e4e9':
        raise ValueError('Corpus drift')
    model.reset()
    test = make_exam(model)
    before = {key: model.cache[key] for key in ('mix', 'paid')}
    with torch.no_grad():
        anchors = model.final(model.cache['anchor'], full=True).softmax(-1)
        blind = model.final(model.cache['blind'], full=True)
    log = dict(plan=sha256(PLAN.read_bytes()).hexdigest(), answers=model.answers, runs={})
    for arm in ARMS:
        model.reset()
        trace = arm.endswith('_trace')
        shipment = synthetic() if arm.startswith('random') else curriculum()
        target = (
            (lambda z: paired_policy(paid(), z))
            if arm.startswith('table')
            else (lambda z: copy_teacher('live', z))
        )
        teach = target(shipment)
        # The external bank is used ONLY to create training records.
        for key, episodes, teacher in (('mix', shipment, teach), ('paid', paid(), target(paid()))):
            batch = [
                teaching_record(model, r, teacher[i] if trace else None)
                for i, r in enumerate(cards(episodes))
            ]
            model.prepare(key, batch)
        fit = consolidate(model, 'live', teach, anchors)
        result = dict(
            fit=fit,
            labels=int(shipment.length.sum()),
            train_tokens=sum(model.stats[key]['tokens'] for key in ('mix', 'paid')),
            input_teacher_tokens=(
                int(shipment.length.sum() + paid().length.sum()) - 256 if trace else 0
            ),
        )
        # All test inputs are re-tokenized from raw messages, never from teaching batches.
        for key, rows in test.items():
            values = free_run(model, rows, trace)
            hits = np.array(values['hits'])
            values['metrics'] = compact(hits) if key == 'exam' else describe(hits, key)
            result[key] = values
        with torch.no_grad():
            after = model.final(model.cache['blind'], full=True)
            kl = torch.nn.functional.kl_div(
                after.log_softmax(-1), blind.softmax(-1), reduction='batchmean'
            )
            result['lang'] = dict(
                changes=int((after.argmax(-1) != blind.argmax(-1)).sum()), mean_kl=float(kl)
            )
        log['runs'][arm] = result
        log['peak'] = model.peak
        OUT.write_text(json.dumps(log, allow_nan=False) + '\n')
        print(arm, *[result[k]['metrics'] for k in test], result['lang'], flush=True)
    model.reset()
    model.cache.update(before)
    return log


if __name__ == '__main__':
    run(boot())
