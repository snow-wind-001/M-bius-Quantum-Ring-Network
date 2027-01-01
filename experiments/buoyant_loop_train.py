"""One delayed consolidation, fixed paid streams, fixed optimizer and teacher controls."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.buoyant_loop_lora import Engine, boot
from mqr.studies.buoyant_loop import (
    OUT,
    PLAN,
    TEACHER,
    WORDS,
    PROBES,
    signature,
    synthetic,
    paid,
    copy_teacher,
    paired_policy,
    simulator,
)

SETUP = PLAN.with_name('buoyant_loop_compute.md')
ARMS = ('paid', 'live', 'end', 'paired')
EPOCHS = 8
LR = 0.0008


def describe(correct: np.ndarray, key: str) -> dict:
    """One score for each individual answer and for every complete four-way interaction."""
    if key == 'exam':
        qa = correct[1024:].reshape(3, 128, 4).all(-1)
        return dict(
            natural=float(correct[:1024].mean()),
            quartet=float(qa.mean()),
            **{f'q{2**(i+1)}': float(v.mean()) for i, v in enumerate(qa)},
            **{f'n{2**i}': float(v.mean()) for i, v in enumerate(correct[:1024].reshape(4, 256))},
        )
    if key in ('old', 'fresh', 'sealed'):
        return dict(
            single=float(correct[:96].mean()),
            q8=float(correct[96:].reshape(16, 4).all(-1).mean()),
            **{
                k: float(part.mean())
                for k, part in zip(('keep', 'take', 'early', 'late'), correct[:96].reshape(4, 24))
            },
        )
    return dict(
        all=float(correct.mean()), first=float(correct[:64].mean()), rest=float(correct[64:].mean())
    )


def source() -> tuple[dict, dict]:
    mix = synthetic()
    targets = {k: copy_teacher(k, mix) for k in ('live', 'end')}
    targets['paired'] = paired_policy(paid(), mix)
    used = torch.arange(8) < mix.length[0, :, None]
    report = {}
    for k in ('end', 'paired'):
        p = targets[k][used]
        q = targets['live'][used]
        report[k] = dict(
            argmax_different=int((p.argmax(1) != q.argmax(1)).sum()),
            mean_tv=float((p - q).abs().sum(-1).mean() / 2),
        )
    exam = simulator(False, WORDS, (), 26407)
    report['external'] = {}
    for k in ('live', 'end'):
        p = copy_teacher(k, exam)[:, -1]
        hit = (p.argmax(-1) == exam.target[0]).numpy()
        report['external'][k] = describe(hit, 'exam')
    return targets, report


@torch.no_grad()
def evaluate(model: Engine, blind: torch.Tensor) -> dict:
    t0 = perf_counter()
    results = {}
    for key, rows in model.cardsets.items():
        order = sorted(range(len(rows)), key=lambda i: len(model.cache[key][i].ids))
        ids = np.empty((len(rows), 2), dtype=np.int64)
        for start in range(0, len(rows), 32):
            subset = order[start : start + 32]
            logits = model.final([model.cache[key][i] for i in subset])
            ids[subset] = (
                torch.stack((logits.argmax(-1), logits[:, model.answers].argmax(-1)), -1).cpu().numpy()
            )
        gold = np.array([r.label for r in rows])
        if key == 'mix' and (gold == -1).all():
            # Unsupervised trajectories have no scoring targets. Never index a label with -1.
            results[key] = dict(ids=ids.tolist())
            continue
        if not np.isin(gold, [0, 1, 2]).all():
            raise ValueError('Unknown assessment label')
        exact = ids[:, 0] == np.array(model.answers)[gold]
        forced = ids[:, 1] == gold
        results[key] = dict(
            native=describe(exact, key),
            forced=describe(forced, key),
            ids=ids.tolist(),
            valid=float(np.isin(ids[:, 0], model.answers).mean()),
        )
    language = model.final(model.cache['blind'])
    flip = language.argmax(-1) != blind.argmax(-1)
    kl = F.kl_div(language.log_softmax(-1), blind.softmax(-1), reduction='none').sum(-1)
    results['lang'] = dict(
        changes=int(flip.sum()),
        mean_kl=float(kl.mean()),
        each_kl=kl.tolist(),
        top=language.argmax(-1).tolist(),
    )
    # Exact deployment check. No hidden states or scores of any external teacher are provided.
    check = [model.cache['exam'][i] for i in (0, 256, 512, 768, 1024, 1025, 1026, 1027)]
    a = model.final(check)
    b = model.final(check, full=True)
    results['native_check'] = dict(
        max_error=float((a - b).abs().max()),
        matches=int((a.argmax(-1) == b.argmax(-1)).sum()),
        top=b.argmax(-1).tolist(),
    )
    results['seconds'] = perf_counter() - t0
    return results


def consolidate(model: Engine, arm: str, teacher: torch.Tensor | None, anchor: torch.Tensor) -> dict:
    """Each episode target carries unit weight. Only the paid final slot or simulated prefix is scored."""
    model.reset()
    start = perf_counter()
    opt = torch.optim.AdamW(model.variables, lr=LR)
    rng = np.random.default_rng(27002)
    logs = []
    for epoch in range(EPOCHS):
        a, b = rng.permutation(128), rng.permutation(128)
        nlls = []
        for pos in range(0, 128, 8):
            opt.zero_grad(set_to_none=True)
            batch = []
            i, j, labels, weights = [], [], [], []
            for item, k in [(s, 'paid') for s in a[pos : pos + 8]] + [
                (s, 'paid' if arm == 'paid' else 'mix') for s in b[pos : pos + 8]
            ]:
                row = model.cache[k][item]
                if k == 'paid':
                    labels.append(torch.eye(3)[model.cardsets[k][item].label])
                    weights.append(1.0)
                    i.append(len(batch))
                    j.append(row.ends[-1])
                else:
                    for t, end in enumerate(row.ends):
                        labels.append(teacher[item, t])
                        weights.append(1 / len(row.ends))
                        i.append(len(batch))
                        j.append(end)
                batch.append(row)
            anchor_id = pos // 8
            batch.append(model.cache['anchor'][anchor_id])
            logits = model.compute(batch, i + [16], j + [batch[-1].ends[-1]])
            logp = logits.log_softmax(-1)
            desired = torch.stack(labels).cuda()
            nll = (
                -(desired * logp[:-1, model.answers]).sum(1) @ torch.tensor(weights, device='cuda') / 16
            )
            kl = F.kl_div(logp[-1], anchor[anchor_id], reduction='sum')
            loss = nll + kl
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.variables, 1.0, error_if_nonfinite=True)
            opt.step()
            nlls.append([float(nll.detach()), float(kl.detach()), float(norm.detach())])
        logs.append(np.mean(nlls, axis=0).tolist())
        if epoch in (0, 3, 7):
            print(arm, epoch + 1, logs[-1], perf_counter() - start, flush=True)
    return dict(
        seconds=perf_counter() - start,
        loss=logs,
        steps=EPOCHS * 16,
        displacement=sum(
            float((v.detach() - z).square().sum())
            for v, z in zip(model.variables, model.init, strict=True)
        )
        ** 0.5,
    )


def admit(run: dict, ext: dict) -> dict:
    old, fresh = run['old']['native'], run['fresh']['native']
    exam = run['exam']['native']
    values = ('natural', 'q2', 'q4', 'q8')
    return dict(
        paid=run['paid']['native']['all'] >= 0.95,
        single=min(old['single'], fresh['single']) >= 0.9,
        guard=min(old['q8'], fresh['q8']) >= 0.8,
        absolute=all(exam[k] >= 0.8 for k in values),
        relative=all(exam[k] >= ext[k] - 0.02 for k in values),
        language=run['lang']['changes'] <= 1 and run['lang']['mean_kl'] <= 0.05,
    )


def study(model: Engine, output: Path = OUT) -> dict:
    assert signature() == 'ae47b021fe0645568850089ba66902a3bab42617f1dc0a5b388277dc4b4a1aa5'
    model.reset()
    targets, info = source()
    with torch.no_grad():
        anchor = model.final(model.cache['anchor']).softmax(-1)
        blind = model.final(model.cache['blind'])
    report = dict(
        config=dict(
            epochs=EPOCHS,
            lr=LR,
            seed=27001,
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(),
            parameters=sum(v.numel() for v in model.variables),
            answers=model.answers,
        ),
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        setup=sha256(SETUP.read_bytes()).hexdigest(),
        teacher=sha256(TEACHER.read_bytes()).hexdigest(),
        cache=model.stats,
        targets=info,
        runs={},
    )
    for arm in ('base',) + ARMS:
        opt = {} if arm == 'base' else consolidate(model, arm, targets.get(arm), anchor)
        run = evaluate(model, blind)
        run['admission'] = admit(run, info['external']['live'])
        run['fit'] = opt
        report['runs'][arm] = run
        report['peak'] = model.peak
        output.write_text(json.dumps(report, allow_nan=False) + '\n')
        print(
            arm,
            run['exam']['native'],
            run['paid']['native'],
            run['fresh']['native'],
            run['lang']['changes'],
            run['lang']['mean_kl'],
            run['native_check'],
            run['seconds'],
            report['peak'],
            flush=True,
        )
    model.reset()
    return report


if __name__ == '__main__':
    study(boot())
