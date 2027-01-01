"""Locked E6 ring-off validation, one new stream. No production checkpoint writes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import relay_consolidate as core
from experiments.bridge_minicpm import score_rows
from experiments.relay_language import CACHE
from mqr.studies.bridge_student import compress, unit

SEED = 63001
EPOCHS = 32
SENTINELS = (
    'Complete this phrase: The sky is',
    'What is two plus seven?', 'What is the capital of France?',
    'Translate the word water into French.', 'In one sentence explain gravity.',
    'Name a month with 28 days.', 'Name an animal that can fly.',
    'What is the opposite of cold?', 'Write the numbers one to three.',
    'Give me a synonym of fast.', 'Which planet do humans live on?',
    'Which is greater, seven or nine?', 'Explain photosynthesis in ten words.',
    'Translate hello to Spanish.', 'Write a Python function that adds two numbers.',
    'What is the plural of child?',
)
LOCK = core.ROOT / 'analysis/relay_consolidate_lock.md'


def digest(params: list[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for x in params:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def gate(scores: dict, sentinel: dict) -> dict:
    """No threshold or comparator is inferred from terminal measurements."""
    new = [f'{fam}-10' for fam in ['standard', 'H0', 'H1', 'H2']]
    average = {arm: float(np.mean([scores[k][arm]['full'] for k in new]))
               for arm in ('distill', 'hard', 'frozen')}
    tests = dict(
        standard=all(scores[f'standard-{q}']['distill']['full'] >= .8 for q in core.RULES),
        old=all(scores[f'standard-{q}']['distill']['full'] >=
                scores[f'standard-{q}']['teacher_binary']-.05 for q in (0, 1)),
        rewrite=all(row['distill']['full'] >= .8 for k, row in scores.items()
                    if not k.startswith('standard')),
        advantage=average['distill'] > max(average['hard'], average['frozen']),
        sentinel=sentinel['distill']['flips'] <= 1 and sentinel['distill']['mean_kl'] <= .05)
    return dict(pass_all=all(tests.values()), tests=tests, average_new=average, deployed=False)


@torch.no_grad()
def general(model, tokenizer, params: list, states: dict, device: str) -> dict:
    """Fixed unrelated prompts, distributions compared against the same frozen prefix."""
    core.restore(params, states['frozen'])
    cache, ref = core.cache_inputs(model, tokenizer, [core.chat(tokenizer, t) for t in SENTINELS], device)
    log_ref = ref.log_softmax(1)
    results = {}
    for arm, state in states.items():
        core.restore(params, state)
        now = core.replay(model, cache)
        kl = (log_ref.exp() * (log_ref - now.log_softmax(1))).sum(1)
        results[arm] = dict(flips=int((ref.argmax(1) != now.argmax(1)).sum()), mean_kl=float(kl.mean()),
                            kl=kl.tolist(), first=now.argmax(1).tolist())
    return results


def attach_paraphrases(teacher) -> tuple[dict, np.ndarray]:
    """Evaluate the frozen teacher on reformulations, retaining its first-12 fit basis."""
    with np.load(core.DEFAULT_CACHE, allow_pickle=False) as original, np.load(CACHE, allow_pickle=False) as f:
        assert np.array_equal(original['v'], f['v'])
        matrix = np.concatenate([original['question'][:12], f['question'][3:].reshape(-1, 1024)]).astype(float)
        v, eps = original['v'], float(original['eps'])
        prompts = np.vstack([original['question_text'][:12], f['text'][3:]])
    q = compress(matrix, 12, 11, .65)
    query = unit(np.column_stack((np.full(len(q), .35), q)))
    rms = 3. * np.sqrt(np.mean(matrix**2, axis=1) + eps)
    replacement = core.Language(teacher.lm.event, query, matrix @ v / rms, rms)
    np.testing.assert_allclose(teacher.lm.query[:12], replacement.query[:12], atol=1e-10, rtol=0.)
    teacher.lm = replacement
    return dict(zip(('standard','H0','H1','H2'), range(4))), prompts


@torch.no_grad()
def evaluate(model, tokenizer, device, teacher, terminal, params, states, ids) -> dict:
    """Keep evaluation data and templates outside the optimizer."""
    families, texts = attach_paraphrases(teacher)
    scores = {}
    for name, family in families.items():
        for q in core.RULES:
            target = core.labels(terminal, q)
            action, _ = teacher.predict(teacher.state(terminal), 12*family+q)
            measured = {arm: [] for arm in states}
            for i in range(0, len(terminal), core.N):
                rows = terminal[i:i+core.N]
                prompts = core.formatted(tokenizer, rows, texts[family, q])
                core.restore(params, states['frozen'])
                cache, frozen_output = core.cache_inputs(model, tokenizer, prompts, device)
                for arm, weights in states.items():
                    if arm == 'frozen':
                        out = frozen_output
                    else:
                        core.restore(params, weights)
                        out = core.replay(model, cache)
                    measured[arm].append(core.grades(out, ids, target[i:i+core.N]))
            item = dict(teacher_binary=float(np.mean(action == target)), truth=target.tolist(),
                        teacher_actions=action.tolist())
            for arm, rows in measured.items():
                item[arm] = {k: (sum([r[k] for r in rows], []) if isinstance(v, list)
                                 else float(np.mean([r[k] for r in rows]))) for k,v in rows[0].items()}
            scores[f'{name}-{q}'] = item
            print(name, q, item['teacher_binary'], *(item[k]['full'] for k in states), flush=True)
    return scores


def main() -> None:
    path, device = core.setup()
    start = core.sync(device)
    model, tokenizer = core.load_frozen(path, device)
    teacher, paid, terminal = core.issue(SEED)
    cache, signals, signed, logits0 = [], [], [], []
    with np.load(core.DEFAULT_CACHE, allow_pickle=False) as f:
        h = torch.from_numpy(f['question']).to(device)
        v = torch.from_numpy(f['v']).to(device)
        eps = float(f['eps'])
        pair = f['token_ids']
    begin = core.sync(device)
    for q, moves, y in paid:
        text = core.formatted(tokenizer, moves, core.QUESTIONS[q])
        ids = core.verify_answer_ids(tokenizer, text[0])
        row, out = core.cache_inputs(model, tokenizer, text, device)
        logits0.append(out)
        cache.append(row)
        signed.append(y)
        actions, correction = teacher.predict(teacher.state(moves), q)
        grade = score_rows(h, v, model.model.norm, model.lm_head.weight, pair, eps,
                           np.full(core.N, q), correction, core.N)
        assert np.array_equal(np.where(np.array(grade['native']) == 0, 1, -1), actions)
        signals.append(grade['delta'])
    prefix_s = core.sync(device)-begin
    params = core.install(model, device, SEED)
    states = dict(frozen=core.snapshot(params))
    with torch.no_grad():
        zero_error = max(float((core.replay(model, row) - raw).abs().max())
                         for row, raw in zip(cache, logits0))
        if zero_error > 1e-5:
            raise RuntimeError(f'Zero-adapter replay mismatch {zero_error}')
    del logits0
    truth = np.stack(signed)
    hard = torch.tensor(truth > 0, device=device, dtype=torch.float32)
    delta = torch.tensor(signals, device=device, dtype=torch.float32)
    correct = (delta >= 0) == (hard > 0)
    distill = torch.where(correct, .5 * (hard + delta.sigmoid()), hard)
    rng = np.random.default_rng(SEED)
    order = [int(j) for _ in range(EPOCHS) for j in rng.permutation(len(cache))]
    training = {}
    for arm, targets in [('hard', hard), ('distill', distill)]:
        core.restore(params, states['frozen'])
        training[arm] = core.optimize(model, params, cache, ids, targets, order, device)
        states[arm] = core.snapshot(params)
        print(arm, 'seconds', training[arm]['seconds'], flush=True)
    train_results = {}
    with torch.no_grad():
        for arm, state in states.items():
            core.restore(params, state)
            per_task = {}
            for q in core.RULES:
                subset = [i for i,p in enumerate(paid) if p[0] == q]
                output = torch.cat([core.replay(model, cache[i]) for i in subset])
                per_task[str(q)] = core.grades(output, ids, truth[subset].ravel())
            train_results[arm] = per_task
            print(arm, 'train', [per_task[str(q)]['full'] for q in core.RULES], flush=True)
    begin = core.sync(device)
    scores = evaluate(model, tokenizer, device, teacher, terminal, params, states, ids)
    unrelated = general(model, tokenizer, params, states, device)
    core.restore(params, states['frozen'])
    report = dict(seed=SEED, epoch_count=EPOCHS, plan=core.sha256(LOCK),
                  code=core.sha256(Path(__file__)), core=core.sha256(Path(core.__file__)),
                  signature={k: digest(v) for k,v in states.items()}, steps=len(order), train=training,
                  training_grades=train_results, terminal=scores, sentinel=unrelated,
                  gate=gate(scores, unrelated), paid=teacher.n, presentations=len(order)*core.N,
                  teacher_correct_per_batch=correct.sum(1).tolist(), teacher_logits=signals,
                  truth=truth.tolist(), parameter_bytes=core.tensor_bytes(params),
                  trainable=sum(p.numel() for p in params), prefix_bytes=core.tensor_bytes(cache),
                  prefix_seconds=prefix_s, zero_error=zero_error, token_ids=ids, device=device,
                  eval_seconds=core.sync(device)-begin, runtime_s=core.sync(device)-start,
                  torch=torch.__version__, precision=torch.get_float32_matmul_precision(),
                  terminal_sha256=hashlib.sha256(terminal.tobytes()).hexdigest())
    if device.startswith('cuda'):
        report['peak_bytes'] = torch.cuda.max_memory_allocated()
    (core.RESULTS / 'relay_consolidate_validate.json').write_text(json.dumps(report,allow_nan=False)+'\n')
    print(report['gate'])


if __name__ == '__main__':
    main()
