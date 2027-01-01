"""E10 off-ring validation. The four candidates never overwrite a deployed model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import relay_consolidate as core
from experiments import relay_consolidate_validate as check
from experiments.bridge_minicpm import score_rows
from mqr.studies.bridge_student import compress, unit

SEEDS = (64001, 64002, 64003)
PLAN = core.ROOT/'analysis/orbit_plan.md'
EPOCHS = 32
ARMS = ('frozen', 'hard', 'hard_kl', 'distill_kl')
# All 16 are training inputs, not the external sentinels.
UNLABELLED = (
    ('What is a compass used for?', 'Describe a bicycle.', 'Who wrote Hamlet?',
     'Give a word that rhymes with light.'),
    ('What color is a ripe banana?', 'Write a short greeting.', 'What does a thermometer measure?',
     'List three types of fruit.'),
    ('Explain why a boat floats.', 'Translate house into German.', 'What is half of twelve?',
     'What sound does a cat make?'),
    ('Spell the word library.', 'How many wheels does a tricycle have?', 'Name a musical instrument.',
     'Which season follows summer?'),
)


def schedule(seed: int, batches: int) -> list[int]:
    """One permutation per epoch, alternating original (0) and H0 (1) banks."""
    rng = np.random.default_rng(seed)
    return [int(i)+(epoch % 2)*batches for epoch in range(EPOCHS)
            for i in rng.permutation(batches)]


def mix(hard: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Only a correct teacher on this wording can soften a paid label."""
    if hard.shape != delta.shape or not torch.all((hard == 0) | (hard == 1)):
        raise ValueError('Mismatched or invalid A probabilities')
    return torch.where((delta >= 0) == (hard > 0), .9*hard+.1*delta.sigmoid(), hard)


def forward_kl(log_ref: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Mean over prompts of KL(frozen || candidate) on the full vocabulary, nats."""
    return (log_ref.exp()*(log_ref-logits.log_softmax(1))).sum(1).mean()


def gate(scores: dict, sentinel: dict) -> dict:
    """Apply all four wordings to the new task, and both old-task margins separately."""
    average = {arm: float(np.mean([scores[f'{w}-10'][arm]['full']
                                   for w in ('standard', 'H0', 'H1', 'H2')])) for arm in ARMS}
    results = {}
    for arm in ARMS:
        tests = dict(
            standard=all(scores[f'standard-{q}'][arm]['full'] >= .8 for q in core.RULES),
            old=all(scores[f'standard-{q}'][arm]['full'] >=
                    scores[f'standard-{q}']['teacher_binary']-.05 for q in (0, 1)),
            rewrite=all(scores[f'{w}-{q}'][arm]['full'] >= .8
                        for w in ('H0', 'H1', 'H2') for q in core.RULES),
            sentinel=sentinel[arm]['flips'] <= 1 and sentinel[arm]['mean_kl'] <= .05)
        results[arm] = tests
    tests = dict(**results['distill_kl'], advantage=average['distill_kl'] >
                 max(average[arm] for arm in ARMS[:-1]))
    return dict(pass_all=all(tests.values()), tests=tests, average_new=average,
                checks_by_arm=results, deployed=False)


def optimize(model, params: list, cache: list, ids: list[int], target: torch.Tensor,
             order: list[int], retention: list, device: str) -> dict:
    """640 full-vocabulary updates. No held-out grades or test prompts used."""
    opt = torch.optim.Adam(params, lr=.001)
    trace = []
    start = core.sync(device)
    for step, i in enumerate(order):
        opt.zero_grad(set_to_none=True)
        previous = core.snapshot(params)
        logits = core.replay(model, cache[i])
        ce = core.full_loss(logits, ids, target[i])
        kl = torch.zeros((), device=device)
        if retention:
            prefix, ref = retention[step % len(retention)]
            kl = forward_kl(ref, core.replay(model, prefix))
        loss = ce+kl
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            norm = sum((a-b).square().sum() for a, b in zip(params, previous)).sqrt()
            trace.append([i, float(ce), float(kl), float(grad), float(norm)])
    return dict(seconds=core.sync(device)-start, trace=trace,
                fields=['batch', 'ce', 'kl', 'gradient_before_clip', 'step'],
                optimizer_bytes=core.tensor_bytes(opt.state), grad_bytes=sum(core.tensor_bytes(p.grad)
                                                                           for p in params),
                anchor_presentations=4*len(order) if retention else 0)


def main(seed: int) -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    device = 'cuda'
    start = core.sync(device)
    model, tokenizer = core.load_frozen(core.DEFAULT_MODEL, device)
    teacher, paid, terminal = core.issue(seed)
    with np.load(core.DEFAULT_CACHE, allow_pickle=False) as f, np.load(check.CACHE, allow_pickle=False) as g:
        np.testing.assert_array_equal(f['v'], g['v'])
        h = np.concatenate([f['question'][:12], g['question'][3]])
        texts = list(f['question_text'][:12])+list(g['text'][3])
        v, eps, pair = f['v'], float(f['eps']), f['token_ids']
    query = compress(h.astype(float), 12, 11, .65)
    query = unit(np.column_stack((np.full(len(query), .35), query)))
    np.testing.assert_allclose(query[:12], teacher.lm.query[:12], rtol=0, atol=1e-10)
    scale = 3*np.sqrt(np.mean(h.astype(float)**2, axis=1)+eps)
    teacher.lm = core.Language(teacher.lm.event, query, h.astype(float) @ v / scale, scale)
    matrix, vector = [torch.as_tensor(x, device=device) for x in (h, v)]
    cache, reference, signed, signals, retention = [], [], [], [], []
    begin = core.sync(device)
    for family in range(2):
        for q, moves, y in paid:
            index = 12*family+q
            prompts = core.formatted(tokenizer, moves, texts[index])
            ids = core.verify_answer_ids(tokenizer, prompts[0])
            prefix, out = core.cache_inputs(model, tokenizer, prompts, device)
            cache.append(prefix)
            reference.append(out)
            signed.append(y)
            actions, correction = teacher.predict(teacher.state(moves), index)
            grade = score_rows(matrix, vector, model.model.norm, model.lm_head.weight, pair, eps,
                               np.full(core.N, index), correction, core.N)
            np.testing.assert_array_equal(np.where(np.asarray(grade['native']) == 0, 1, -1), actions)
            signals.append(grade['delta'])
    for group in UNLABELLED:
        prefix, out = core.cache_inputs(model, tokenizer, [core.chat(tokenizer, t) for t in group], device)
        retention.append((prefix, out.log_softmax(1)))
    prefix_s = core.sync(device)-begin
    params = core.install(model, device, seed)
    states = dict(frozen=core.snapshot(params))
    with torch.no_grad():
        zero_error = max(float((core.replay(model, row)-raw).abs().max())
                         for row, raw in zip(cache, reference))
        if zero_error > 1e-5:
            raise RuntimeError(f'Zero-adapter error {zero_error}')
    del reference
    truth = np.stack(signed)
    hard = torch.tensor(truth > 0, device=device, dtype=torch.float32)
    delta = torch.tensor(signals, device=device, dtype=torch.float32)
    order = schedule(seed, len(paid))
    training = {}
    for arm in ARMS[1:]:
        core.restore(params, states['frozen'])
        targets = mix(hard, delta) if arm == 'distill_kl' else hard
        anchors = [] if arm == 'hard' else retention
        training[arm] = optimize(model, params, cache, ids, targets, order, anchors, device)
        states[arm] = core.snapshot(params)
        print(seed, arm, 'seconds', training[arm]['seconds'], flush=True)
    train_scores = {}
    with torch.no_grad():
        for arm, state in states.items():
            core.restore(params, state)
            train_scores[arm] = {}
            for family in range(2):
                for q in core.RULES:
                    subset = [i+family*len(paid) for i, (task, _, _) in enumerate(paid) if task == q]
                    output = torch.cat([core.replay(model, cache[i]) for i in subset])
                    train_scores[arm][f'{family}-{q}'] = core.grades(output, ids, truth[subset].ravel())
    begin = core.sync(device)
    scores = check.evaluate(model, tokenizer, device, teacher, terminal, params, states, ids)
    unrelated = check.general(model, tokenizer, params, states, device)
    core.restore(params, states['frozen'])
    sources = [PLAN, Path(__file__).resolve(), Path(check.__file__), Path(core.__file__),
               core.DEFAULT_CACHE, check.CACHE, core.ROOT/'experiments/bridge_qwen_lora.py',
               core.ROOT/'mqr/studies/bridge_student.py', core.ROOT/'mqr/studies/bridge_board.py',
               core.ROOT/'experiments/bridge_minicpm.py', core.ROOT/'experiments/bridge_qwen.py',
               core.ROOT/'mqr/minicpm.py']
    report = dict(seed=seed, epochs=EPOCHS, steps=len(order), gate=gate(scores, unrelated),
                  paid=teacher.n, presentations=len(order)*core.N, arm_order=ARMS,
                  teacher_logits=signals, truth=truth.tolist(), anchors=UNLABELLED,
                  teacher_correct_per_batch=((delta >= 0) == (hard > 0)).sum(1).tolist(),
                  train=training, training_grades=train_scores, terminal=scores, sentinel=unrelated,
                  trainable=sum(p.numel() for p in params), parameter_bytes=core.tensor_bytes(params),
                  prefix_bytes=core.tensor_bytes(cache), anchor_bytes=core.tensor_bytes(retention),
                  prefix_seconds=prefix_s, zero_error=zero_error, token_ids=ids, device=device,
                  eval_seconds=core.sync(device)-begin, runtime_s=core.sync(device)-start,
                  peak_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, precision=torch.get_float32_matmul_precision(),
                  signature={k:check.digest(v) for k,v in states.items()},
                  terminal_sha256=hashlib.sha256(terminal.tobytes()).hexdigest(),
                  paid_sha256=hashlib.sha256(np.stack([p[1] for p in paid]).tobytes()).hexdigest(),
                  sources={str(p.relative_to(core.ROOT)):core.sha256(p) for p in sources},
                  model_sha256=core.sha256(core.DEFAULT_MODEL/'model.safetensors'))
    (core.RESULTS/f'orbit_consolidate_{seed}.json').write_text(json.dumps(report, allow_nan=False)+'\n')
    print(seed, report['gate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int, choices=SEEDS)
    main(parser.parse_args().seed)
