"""E6 closed-ring Qwen adapter. Shared utilities and the 32-example development probe."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.bridge_minicpm import COLS, RESULTS, ROOT, last_live, sha256
from experiments.bridge_prompts import QUESTIONS
from experiments.bridge_qwen import DEFAULT_CACHE, DEFAULT_MODEL, load_frozen
from experiments.bridge_qwen_lora import prompts, restore, snapshot, sync, tensor_bytes
from mqr.minicpm import LoRALinear
from mqr.studies.bridge_board import Drill, labels
from mqr.studies.bridge_student import Language, Student

LAYER = 25
N = 16
RULES = (0, 1, 10)
PLAN = ROOT / 'analysis/relay_consolidate_plan.md'


def issue(seed: int) -> tuple[Student, list[tuple], np.ndarray]:
    """Generate the original E5 history schedule without passing evaluation labels."""
    drill = Drill(seed)
    _, terminal = (np.vstack([drill.draw() for _ in range(8)]) for _ in range(2))
    batches = [[drill.draw() for _ in range(n)] for n in (8, 8, 4, 4)]
    teacher = Student(Language.load(DEFAULT_CACHE))
    paid = []
    for phase, q in enumerate(RULES):
        for moves in batches[phase]:
            state = teacher.state(moves)
            action, _ = teacher.predict(state, q)
            reward = drill.act(moves, action, q)
            y = np.where(reward, action, -action)
            teacher.feedback(state, q, y)
            paid.append((q, moves, y))
        teacher.retain(state, q, y, reuse=phase < 2)
    assert teacher.n == 320
    return teacher, paid, terminal


def chat(tokenizer, prompt: str) -> str:
    """Use the checkpoint chat template in non-thinking mode."""
    return tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                         tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def compact(moves: np.ndarray, text: str) -> list[str]:
    """Convert four public moves to compact, ordered coordinates and append the question."""
    result = []
    for row in moves:
        history = '; '.join(f"{('Black', 'White')[i % 2]} {COLS[p % 10]}{p // 10 + 1}"
                            for i, p in enumerate(row))
        result.append('Moves in order: ' + history + '. ' + text)
    return result


def formatted(tokenizer, moves: np.ndarray, text: str) -> list[str]:
    return [chat(tokenizer, x) for x in compact(moves, text)]


def verify_answer_ids(tokenizer, example: str) -> list[int]:
    """Verify that both answers are a single continuation token, without a space."""
    ids = []
    for word in ('A', 'B'):
        suffix = tokenizer.encode(word, add_special_tokens=False)
        if len(suffix) != 1 or tokenizer.encode(example + word) != tokenizer.encode(example) + suffix:
            raise ValueError('Unexpected answer boundary')
        ids.append(suffix[0])
    return ids


@torch.no_grad()
def cache_inputs(model, tokenizer, texts: list[str], device: str) -> tuple[tuple, torch.Tensor]:
    """Freeze all prefix blocks and capture complete native inputs of block 26."""
    tokens = tokenizer(texts, add_special_tokens=False, return_tensors='pt', padding=True).to(device)
    mask = tokens['attention_mask']
    tokens['position_ids'] = (mask.long().cumsum(1) - 1).masked_fill(mask == 0, 0)
    saved = []

    def capture(_module, args, kwargs):
        saved.append((args[0], kwargs, mask))

    hook = model.model.layers[LAYER].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        original = model.model(**tokens, use_cache=False, return_dict=True)
    finally:
        hook.remove()
    return saved[0], model.lm_head(last_live(original.last_hidden_state, mask))


def replay(model, data: tuple) -> torch.Tensor:
    """Differentiable complete suffix and full-vocabulary head, with no ring."""
    x, kwargs, mask = data
    for block in model.model.layers[LAYER:]:
        x = block(x, **kwargs)
    return model.lm_head(model.model.norm(last_live(x, mask)))


def install(model, device: str, seed: int) -> list[torch.Tensor]:
    """Install rank-eight adapters on block-26 attention and two MLP projections."""
    torch.manual_seed(seed)
    layer = model.model.layers[LAYER]
    for module, names in ((layer.self_attn, ['q_proj', 'k_proj', 'v_proj', 'o_proj']),
                          (layer.mlp, ['up_proj', 'down_proj'])):
        for name in names:
            wrapper = LoRALinear(getattr(module, name), rank=8, alpha=16, dropout=0.)
            setattr(module, name, wrapper.to(device).eval())
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) == 12
    return params


def grades(logits: torch.Tensor, ids: list[int], signed: np.ndarray) -> dict:
    """Score native A/B rows and the exact full-vocabulary winner."""
    signed = np.asarray(signed)
    pair = logits[:, ids]
    action = np.where(pair.argmax(1).cpu().numpy() == 0, 1, -1)
    full = logits.argmax(1).cpu().numpy()
    return dict(binary=float(np.mean(action == signed)),
                full=float(np.mean(full == np.where(signed > 0, *ids))),
                ab_top=float(np.isin(full, ids).mean()),
                mass=float(logits.softmax(1)[:, ids].sum(1).mean()),
                delta=(pair[:, 0] - pair[:, 1]).tolist(),
                actions=action.tolist(), argmax=full.tolist())


def full_loss(logits: torch.Tensor, ids: list[int], target_a: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on the entire vocabulary, with fractional mass only on A and B."""
    nll = -logits.log_softmax(1)[:, ids]
    return (target_a*nll[:, 0] + (1-target_a)*nll[:, 1]).mean()


def optimize(model, params: list[torch.Tensor], cache: list[tuple], ids: list[int],
             targets: torch.Tensor, order: list[int], device: str, lr: float = .001) -> dict:
    """Fixed order of paid batches. Never query terminal results or early-stop."""
    start = sync(device)
    optimizer = torch.optim.Adam(params, lr=lr)
    trace = []
    for i in order:
        optimizer.zero_grad(set_to_none=True)
        previous = snapshot(params)
        logits = replay(model, cache[i])
        loss = full_loss(logits, ids, targets[i])
        loss.backward()
        norm = nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            step = sum((a-b).square().sum() for a, b in zip(params, previous)).sqrt()
        trace.append(dict(batch=i, loss=float(loss.detach()), gradient=float(norm), step=float(step)))
    return dict(seconds=sync(device)-start, updates=trace, optimizer_bytes=tensor_bytes(optimizer.state),
                gradient_bytes=sum(tensor_bytes(p.grad) for p in params))


def setup() -> tuple[Path, str]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    return args.model, args.device


def main() -> None:
    path, device = setup()
    start = sync(device)
    seed = 5101
    model, tokenizer = load_frozen(path, device)
    _, paid, _ = issue(seed)
    selected = paid[16:18]
    cache, plain, before = [], [], []
    y = np.concatenate([batch[-1] for batch in selected])
    for q, moves, signed in selected:
        assert q == 10 and np.array_equal(signed, labels(moves, q))
        text = formatted(tokenizer, moves, QUESTIONS[q])
        ids = verify_answer_ids(tokenizer, text[0])
        row, logits = cache_inputs(model, tokenizer, text, device)
        cache.append(row)
        before.append(logits)
        _, baseline = cache_inputs(model, tokenizer, prompts(moves, q), device)
        plain.append(baseline)
    params = install(model, device, seed)
    initial = snapshot(params)
    with torch.no_grad():
        err = max(float((replay(model, row)-logits).abs().max()) for row, logits in zip(cache, before))
        if err > 1e-5:
            raise RuntimeError(f'Zero adapter replay error {err}')
    targets = torch.as_tensor((y > 0).reshape(-1, N), dtype=torch.float32, device=device)
    trained = optimize(model, params, cache, ids, targets, [0, 1]*32, device)
    with torch.no_grad():
        after = torch.cat([replay(model, row) for row in cache])
    results = dict(seed=seed, raw=grades(torch.cat(plain), [362, 425], y),
                   chat=grades(torch.cat(before), ids, y), trained=grades(after, ids, y),
                   train=trained, trainable=sum(p.numel() for p in params), prefix_bytes=tensor_bytes(cache),
                   parameter_bytes=tensor_bytes(params), zero_error=err, token_ids=ids, device=device,
                   plan_sha256=sha256(PLAN), code_sha256=sha256(Path(__file__)), elapsed=sync(device)-start)
    restore(params, initial)
    if device.startswith('cuda'):
        results['peak_bytes'] = torch.cuda.max_memory_allocated()
    (RESULTS / 'relay_consolidate_dev.json').write_text(json.dumps(results, allow_nan=False)+'\n')
    for arm in ['raw', 'chat', 'trained']:
        print(arm, {k: v for k, v in results[arm].items() if not isinstance(v, list)})
    print('time', trained['seconds'], 'total', results['elapsed'])


if __name__ == '__main__':
    main()
