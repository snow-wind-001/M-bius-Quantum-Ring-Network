"""Single-seed ring-off Qwen3 distillation pilot, fixed before any adapter training."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.bridge_minicpm import EVENT_TEXT, RESULTS, ROOT, last_live, score_rows, sha256, token_pair
from experiments.bridge_online import curriculum
from experiments.bridge_prompts import QUESTIONS
from experiments.bridge_qwen import DEFAULT_CACHE, DEFAULT_MODEL, load_frozen
from mqr.minicpm import LoRALinear
from mqr.studies.bridge_board import Drill, labels
from mqr.studies.bridge_student import Language, Student

SEED = 5101
Q = 10
N = 16
EPOCHS = 8
PLAN = ROOT / 'analysis/bridge_qwen_lora_plan.md'


def teacher() -> tuple[Student, np.ndarray, np.ndarray, np.ndarray]:
    """Issue the same paid drill windows as the first three related phases in E5."""
    stream = Drill(SEED)
    _, terminal = (np.vstack([stream.draw() for _ in range(8)]) for _ in range(2))
    batches = [[stream.draw() for _ in range(n)] for n in (8, 8, 4, 4)]
    frozen = Student(Language.load(DEFAULT_CACHE))
    observed = []
    schedule = curriculum(SEED, 0, 'related')[:3]
    assert schedule == [(0, 0), (1, 1), (2, Q)]
    for phase, q in schedule:
        for moves in batches[phase]:
            state = frozen.state(moves)
            action, _ = frozen.predict(state, q)
            correct = stream.act(moves, action, q)
            y = np.where(correct, action, -action)
            frozen.feedback(state, q, y)
            if phase == 2:
                observed.append(y)
        frozen.retain(state, q, y, reuse=phase < 2)
    train = np.vstack(batches[2])
    signed = np.concatenate(observed)
    assert np.array_equal(signed, labels(train, Q)) and frozen.n == 320
    return frozen, train, signed, terminal


def prompts(moves: np.ndarray, q: int) -> list[str]:
    """Concatenate four displayed moves and one question. No outputs or hidden state."""
    return ['\n'.join([EVENT_TEXT[(t % 2)*100 + p] for t, p in enumerate(row)] + [QUESTIONS[q]])
            for row in moves]


@torch.no_grad()
def prefix(model, tokenizer, texts: list[str], device: str) -> tuple:
    """Cache layer-27 inputs and native call arguments from a no-gradient pass."""
    batch = tokenizer(texts, padding=True, return_tensors='pt').to(device)
    mask = batch['attention_mask']
    batch['position_ids'] = (mask.long().cumsum(1) - 1).masked_fill(mask == 0, 0)
    saved = []

    def pre_hook(_module, args, kwargs):
        saved.append((args[0], kwargs, mask))

    hook = model.model.layers[-1].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        result = model.model(**batch, use_cache=False, return_dict=True)
    finally:
        hook.remove()
    assert len(saved) == 1
    return saved[0], last_live(result.last_hidden_state, mask)


def replay(model, cache: tuple) -> torch.Tensor:
    """Only the final block is trainable. Retain attention to the entire move prompt."""
    x, kwargs, mask = cache
    hidden = model.model.layers[-1](x, **kwargs)
    return model.model.norm(last_live(hidden, mask))


def tensor_bytes(obj) -> int:
    """Logical storage of nested tensor fields, excluding Python/container overhead."""
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(tensor_bytes(v) for v in obj)
    return 0


def install(model, device: str) -> list[torch.Tensor]:
    """Train q/v LoRA only. Initial low-rank residual equals zero."""
    torch.manual_seed(SEED)
    attn = model.model.layers[-1].self_attn
    for name in ('q_proj', 'v_proj'):
        wrapped = LoRALinear(getattr(attn, name), rank=4, alpha=8., dropout=0.)
        setattr(attn, name, wrapped.to(device).eval())
    params = [v for v in model.parameters() if v.requires_grad]
    if len(params) != 4 or sum(v.numel() for v in params) != 20480:
        raise RuntimeError('Unexpected trainable parameter set')
    return params


@torch.no_grad()
def restore(params: list[torch.Tensor], state: list[torch.Tensor]) -> None:
    for p, value in zip(params, state, strict=True):
        p.copy_(value)


def snapshot(params: list[torch.Tensor]) -> list[torch.Tensor]:
    return [p.detach().clone() for p in params]


def sync(device: str) -> float:
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    return time.perf_counter()


def fit(model, params: list[torch.Tensor], batches: list[tuple], w: torch.Tensor,
        targets: torch.Tensor, device: str) -> dict:
    """Use the same fixed batch sequence and optimizer for both arms."""
    start = sync(device)
    optimizer = torch.optim.Adam(params, lr=.001)
    trace = []
    for _ in range(EPOCHS):
        for i, batch in enumerate(batches):
            previous = snapshot(params)
            optimizer.zero_grad(set_to_none=True)
            ab = nn.functional.linear(replay(model, batch), w)
            loss = nn.functional.binary_cross_entropy_with_logits(
                ab[:, 0] - ab[:, 1], targets[i*N:(i+1)*N])
            loss.backward()
            grad = nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                step = sum((p-b).square().sum() for p, b in zip(params, previous)).sqrt()
            trace.append(dict(loss=float(loss.detach()), raw_gradient=float(grad), step=float(step)))
    seconds = sync(device)-start
    return dict(seconds=seconds, optimizer_bytes=tensor_bytes(optimizer.state),
                gradient_bytes=sum(tensor_bytes(p.grad) for p in params), trace=trace)


@torch.no_grad()
def evaluate(model, params: list[torch.Tensor], states: dict, data: list[tuple],
             ids: np.ndarray, target: np.ndarray) -> dict:
    """Score identical cached observations, switching only the last-layer adapter."""
    stats = {}
    truth = target > 0
    for arm, snapshot_ in states.items():
        restore(params, snapshot_)
        rows = [model.lm_head(replay(model, batch)) for batch in data]
        scores = torch.cat(rows)
        delta = (scores[:, int(ids[0])] - scores[:, int(ids[1])]).cpu().numpy()
        pred = delta >= 0
        if arm == 'frozen':
            base = pred
            base_delta = delta
        argmax = scores.argmax(1).cpu().numpy()
        stats[arm] = dict(accuracy=float(np.mean(pred == truth)),
                          full_accuracy=float(np.mean(argmax == ids[(~truth).astype(int)])),
                          full_ab=int(np.isin(argmax, ids).sum()),
                          mass=float(scores.softmax(1)[:, ids.tolist()].sum(1).mean()),
                          flips=int(np.sum(base != pred)),
                          margin_drift=float(np.mean(np.abs(delta-base_delta))),
                          delta=delta.tolist(), argmax=argmax.tolist())
    return stats


def admission(scores: dict) -> bool:
    """A single exploratory pass can motivate replication, never automatic deployment."""
    for q in (Q, Q+12):
        r = scores[str(q)]
        new = r['distill']['accuracy']
        if new < .8 or new <= max(r['frozen']['accuracy'], r['hard']['accuracy']):
            return False
    for q in (0, 1, 12, 13):
        r = scores[str(q)]
        if r['distill']['accuracy'] < max(.8, r['frozen']['accuracy']-.05):
            return False
    return True


def run(path: Path, device: str) -> dict:
    """Never update the ring teacher after the paid demonstration stream."""
    start = sync(device)
    frozen, train, y, terminal = teacher()
    teacher_s = sync(device)-start
    model, tokenizer = load_frozen(path, device)
    _, ids = token_pair(tokenizer, QUESTIONS)
    norm, w = model.model.norm, model.lm_head.weight
    with np.load(DEFAULT_CACHE, allow_pickle=False) as f:
        h = torch.from_numpy(f['question']).to(device)
        v = torch.from_numpy(f['v']).to(device)
        eps = float(f['eps'])
        assert np.array_equal(f['token_ids'], ids) and np.array_equal(f['question_text'], QUESTIONS)
    teacher_action, shift = frozen.predict(frozen.state(train), Q)
    raw = score_rows(h, v, norm, w, ids, eps, np.full(64, Q), shift, N)
    assert np.array_equal(np.where(np.array(raw['native']) == 0, 1, -1), teacher_action)
    hard = torch.as_tensor(y > 0, dtype=torch.float32, device=device)
    good = torch.as_tensor(teacher_action == y, device=device)
    soft = torch.sigmoid(torch.tensor(raw['delta'], dtype=torch.float32, device=device))
    distill = torch.where(good, .5 * (hard + soft), hard)
    cache, expected = [], []
    begin = sync(device)
    for i in range(0, len(train), N):
        row, target = prefix(model, tokenizer, prompts(train[i:i+N], Q), device)
        cache.append(row)
        expected.append(target)
    prefix_s = sync(device)-begin
    params = install(model, device)
    states = dict(frozen=snapshot(params))
    with torch.no_grad():
        error = max(float((replay(model, a)-b).abs().max()) for a, b in zip(cache, expected))
    if error > 1e-5:
        raise RuntimeError('Zero-LoRA replay mismatch')
    paired_w = w[ids.tolist()].detach()
    training = {}
    for arm, targets in [('hard', hard), ('distill', distill)]:
        restore(params, states['frozen'])
        training[arm] = fit(model, params, cache, paired_w, targets, device)
        states[arm] = snapshot(params)
    train_scores = evaluate(model, params, states, cache, ids, y)
    begin = sync(device)
    results, reference = {}, {}
    for q in [0, 1, Q, 12, 13, Q+12]:
        restore(params, states['frozen'])
        batches = [prefix(model, tokenizer, prompts(terminal[i:i+N], q), device)[0]
                   for i in range(0, len(terminal), N)]
        target = labels(terminal, q % 12)
        results[str(q)] = evaluate(model, params, states, batches, ids, target)
        reference[str(q)] = float(np.mean(frozen.predict(frozen.state(terminal), q)[0] == target))
        del batches
    restore(params, states['frozen'])
    terminal_s = sync(device)-begin
    return dict(seed=SEED, axis=0, question=Q, train_source_sha256=hashlib.sha256(train.tobytes()).hexdigest(),
                terminal_sha256=hashlib.sha256(terminal.tobytes()).hexdigest(), terminal_n=len(terminal),
                teacher_labels=frozen.n, teacher_correct=int(good.sum()), teacher_s=teacher_s,
                teacher_terminal=reference, teacher_logits=raw['delta'], teacher_train_actions=teacher_action.tolist(),
                truth=y.tolist(), training=training, train_scores=train_scores, terminal=results,
                student_labels_reused=len(y), label_exposures_per_arm=len(y)*EPOCHS, epochs=EPOCHS,
                zero_residual_error=error, trainable=sum(v.numel() for v in params),
                parameter_bytes=tensor_bytes(params), prefix_bytes=tensor_bytes(cache), prefix_s=prefix_s,
                terminal_s=terminal_s, candidate_pass=admission(results), deployed=False,
                token_ids=ids.tolist(), plan_sha256=sha256(PLAN), cache_sha256=sha256(DEFAULT_CACHE))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start = sync(args.device)
    out = run(args.model, args.device)
    out.update(runtime_s=sync(args.device)-start, code_sha256=sha256(Path(__file__)),
               model_sha256=sha256(args.model / 'model.safetensors'),
               dtype='float32', torch=torch.__version__, device=args.device)
    if args.device.startswith('cuda'):
        out['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
    (RESULTS / 'bridge_qwen_lora.json').write_text(json.dumps(out, allow_nan=False) + '\n')
    print({k: out[k] for k in ('candidate_pass', 'teacher_correct', 'teacher_terminal',
                               'zero_residual_error', 'prefix_bytes', 'runtime_s')})
    for key, values in {'train': out['train_scores'], **out['terminal']}.items():
        print(key, [(arm, x['accuracy'], x['full_accuracy']) for arm, x in values.items()])


if __name__ == '__main__':
    main()
