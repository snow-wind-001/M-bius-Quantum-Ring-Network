"""Cache frozen MiniCPM5 inputs before its final RMSNorm and score native vocabulary."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from experiments.bridge_prompts import QUESTIONS
from mqr.minicpm import load_minicpm_awq_encoder

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path.home() / 'checkpoints/MiniCPM5-1B-AWQ-INT4'
DEFAULT_CACHE = ROOT / '.external/bridge_minicpm.npz'
RESULTS = ROOT / 'analysis/results'
COLS = 'ABCDEFGHJK'
EVENT_TEXT = tuple(f'{color} plays at {col}{row}'
                   for color in ('Black', 'White')
                   for row in range(1, 11) for col in COLS)


def sha256(path: Path) -> str:
    """Hash a file without holding another copy of the checkpoint."""
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2 ** 20), b''):
            h.update(block)
    return h.hexdigest()


def token_pair(tokenizer, questions: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """Verify that appending an answer adds exactly one ID in each actual context."""
    for forms in ([' A', ' B'], ['A', 'B']):
        tokens = [tokenizer.encode(x, add_special_tokens=False) for x in forms]
        if any(len(t) != 1 for t in tokens) or tokens[0] == tokens[1]:
            continue
        if all(tokenizer.encode(q + x) == tokenizer.encode(q) + ids
               for q in questions for x, ids in zip(forms, tokens)):
            return forms, np.array(tokens, dtype=np.int64).ravel()
    raise ValueError('No unambiguous single-token pair in all question contexts')


def last_live(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Select [B,D] from [B,T,D] at the final non-padding token of each row."""
    if x.shape[:2] != mask.shape or not torch.all(mask.any(1)):
        raise ValueError('Expected a nonempty attention mask for each sequence')
    positions = torch.arange(mask.shape[1], device=mask.device) * mask
    return x[torch.arange(len(x), device=x.device), positions.max(1).values]


@torch.inference_mode()
def encode(encoder, texts: Sequence[str], batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture pre-norm residuals and actual post-norm outputs, no history or KV reuse."""
    captures, outputs = [], []

    def capture(_layer, inputs):
        captures.append(last_live(inputs[0], mask).clone())

    handle = encoder.backbone.norm.register_forward_pre_hook(capture)
    try:
        for start in range(0, len(texts), batch):
            tokens = encoder.tokenizer(list(texts[start:start + batch]), padding=True,
                                       add_special_tokens=True, return_tensors='pt')
            ids = tokens['input_ids'].to(encoder.device)
            mask = tokens['attention_mask'].to(encoder.device)
            positions = (mask.long().cumsum(1) - 1).masked_fill(mask == 0, 0)
            output = encoder.backbone(input_ids=ids, attention_mask=mask,
                                      position_ids=positions, use_cache=False, return_dict=True)
            outputs.append(last_live(output.last_hidden_state, mask))
    finally:
        handle.remove()
    if len(captures) != len(outputs):
        raise RuntimeError('Expected exactly one call of the terminal RMSNorm per batch')
    return torch.cat(captures), torch.cat(outputs)


def head_tensors(path: Path, device: str) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Load actual FP16 head and gain, returning FP32 values and raw row-major SHA-256."""
    from safetensors import safe_open

    with safe_open(path / 'model.safetensors', framework='pt', device='cpu') as archive:
        if 'lm_head.bias' in archive.keys():
            raise ValueError('The raw numerator identity requires an unbiased head')
        w = archive.get_tensor('lm_head.weight')
        g = archive.get_tensor('model.norm.weight')
        if w.shape != (130560, 1536) or g.shape != (1536,):
            raise ValueError('Unexpected MiniCPM checkpoint dimensions')
        digest = hashlib.sha256(memoryview(w.contiguous().numpy())).hexdigest()
        return w.to(device=device, dtype=torch.float32), g.to(device=device, dtype=torch.float32), digest


def numerator_vector(w: torch.Tensor, g: torch.Tensor, ids: np.ndarray) -> torch.Tensor:
    """Compute g times the native row difference in double precision, shape [D]."""
    return g.double() * (w[int(ids[0])].double() - w[int(ids[1])].double())


def validate_shifts(q: np.ndarray, shift: np.ndarray, count: int) -> None:
    """Require integer zero-based IDs and finite scalar shifts with no broadcasting."""
    if (q.dtype.kind not in 'iu' or q.ndim != 1 or len(q) == 0 or shift.shape != q.shape
            or shift.dtype.kind not in 'iuf' or not np.isfinite(shift).all()
            or q.min() < 0 or q.max() >= count):
        raise ValueError('Expected question_id [N] in range and finite shift [N]')


@torch.inference_mode()
def score_rows(h: torch.Tensor, v: torch.Tensor, norm: nn.Module, w: torch.Tensor,
               ids: np.ndarray, eps: float, q: np.ndarray, shift: np.ndarray,
               batch: int) -> dict:
    """Evaluate every shifted row via RMSNorm and all vocabulary logits, in input order."""
    validate_shifts(q, shift, len(h))
    if batch <= 0 or not v.square().sum() > 0:
        raise ValueError('Require positive batch size and nonzero direction')
    vector = v.double()
    direction = vector / vector.dot(vector)
    pair = torch.as_tensor(ids, dtype=torch.long, device=w.device)
    fields = ('native', 'is_ab', 'mass', 'argmax', 'delta', 'ab_logits', 'analytic_delta')
    result = {key: [] for key in fields}
    for i in range(0, len(q), batch):
        idx = torch.as_tensor(q[i:i + batch].astype(np.int64), device=w.device)
        step = torch.as_tensor(shift[i:i + batch], dtype=torch.float64, device=w.device)
        x = h[idx].double()
        z = x + step[:, None] * direction
        expected = (x @ vector + step) / torch.sqrt(z.square().mean(1) + eps)
        logits = nn.functional.linear(norm(z.to(w.dtype)), w)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite full-vocabulary logits')
        ab = logits.index_select(1, pair)
        winner = logits.argmax(1)
        values = (ab.argmax(1), (winner[:, None] == pair).any(1),
                  logits.softmax(1).index_select(1, pair).sum(1),
                  winner, ab[:, 0] - ab[:, 1], ab, expected)
        for key, value in zip(fields, values):
            result[key].extend(value.cpu().tolist())
    delta = np.asarray(result['delta'])
    analytic = np.asarray(result['analytic_delta'])
    result['audit'] = dict(n=len(q), max_abs_delta_error=float(np.abs(delta - analytic).max()),
                           native_vs_analytic_disagreements=int(((delta < 0) != (analytic < 0)).sum()),
                           tied_native=int((delta == 0).sum()),
                           full_top1_ab=int(sum(result['is_ab'])),
                           mean_ab_mass=float(np.mean(result['mass'])))
    return result


def range3(value: torch.Tensor) -> list[float]:
    """Minimum, midpoint quantile and maximum of a one-dimensional tensor."""
    return np.quantile(value.detach().cpu().numpy(), [0, 0.5, 1]).tolist()


@torch.inference_mode()
def extract(path: Path, cache: Path, device: str, batch: int) -> dict:
    """Run MiniCPM once on isolated moves and late questions. The cache has no labels."""
    torch.manual_seed(0)
    encoder = load_minicpm_awq_encoder(path, device=device, dtype=torch.float32)
    encoder.eval().requires_grad_(False)
    for name, p in encoder.named_lora_parameters():
        if name.endswith('lora_B') and torch.count_nonzero(p):
            raise RuntimeError('LoRA must contribute zero')
    forms, ids = token_pair(encoder.tokenizer, QUESTIONS)
    for text in EVENT_TEXT:
        last = encoder.tokenizer.encode(text)[-1]
        if encoder.tokenizer.decode([last]) != text.split()[-1][1:]:
            raise ValueError(f'Row digit lost for {text}')
    norm = encoder.backbone.norm
    eps = float(norm.variance_epsilon)
    w, g, digest = head_tensors(path, device)
    if not torch.equal(norm.weight, g):
        raise RuntimeError('Loaded model gain differs from original checkpoint')
    v = numerator_vector(w, g, ids)
    question, final = encode(encoder, QUESTIONS, batch)
    event, event_final = encode(encoder, EVENT_TEXT, batch)
    for x, post in ((event, event_final), (question, final)):
        torch.testing.assert_close(norm(x), post, atol=1e-5, rtol=1e-5)
        if not torch.isfinite(x).all():
            raise FloatingPointError('Nonfinite input features')
    base = score_rows(question, v, norm, w, ids, eps, np.arange(len(QUESTIONS)),
                      np.zeros(len(QUESTIONS)), batch)
    # Independently use post-norm output from the original model and its A/B rows.
    raw_ab = final.double() @ w[ids.tolist()].double().T
    check = np.abs(raw_ab.cpu().numpy() - np.asarray(base['ab_logits']))
    if check.max() >= 1e-3 or base['audit']['max_abs_delta_error'] >= 1e-3:
        raise RuntimeError('Native score reconstruction failed')
    rms = torch.sqrt(question.double().square().mean(1) + eps)
    numerator = question.double() @ v
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, event=event.cpu().numpy().reshape(2, 100, -1),
             event_text=np.asarray(EVENT_TEXT).reshape(2, 100), question=question.cpu().numpy(),
             question_text=np.asarray(QUESTIONS), g=g.cpu().numpy(), v=v.cpu().numpy(), eps=eps,
             token_ids=ids, head_sha256=digest)
    return dict(head_sha256=digest, token_forms=forms, token_ids=ids.tolist(), eps=eps,
                hidden_size=encoder.hidden_size, vocab_size=len(w), frozen=True,
                questions=len(QUESTIONS), events=len(EVENT_TEXT), v_norm=float(v.norm()),
                event_rms_range=range3(event.square().mean(1).sqrt()),
                question_rms_range=range3(rms), question_l2_range=range3(question.norm(dim=1)),
                question_postnorm_l2_range=range3(final.norm(dim=1)),
                base_numerator_range=range3(numerator), base_delta_range=range3(numerator / rms),
                direct_postnorm_logits_max_abs_error=float(check.max()),
                base=base, cache_sha256=sha256(cache),
                model_sha256=sha256(path / 'model.safetensors'),
                config_sha256=sha256(path / 'config.json'),
                tokenizer_sha256=sha256(path / 'tokenizer.json'))


@torch.inference_mode()
def score_file(path: Path, cache: Path, source: Path, device: str, batch: int) -> dict:
    """Reconstruct the checkpoint's native RMSNorm/head, avoiding a second backbone load."""
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    w, g, digest = head_tensors(path, device)
    with np.load(cache, allow_pickle=False) as data:
        ids, eps = data['token_ids'], float(data['eps'])
        v = numerator_vector(w, g, ids)
        h = torch.from_numpy(data['question']).to(device)
        if (digest != str(data['head_sha256']) or not np.array_equal(data['g'], g.cpu().numpy())
                or not np.array_equal(data['v'], v.cpu().numpy())
                or not np.array_equal(data['question_text'], QUESTIONS)
                or eps != json.loads((path / 'config.json').read_text())['rms_norm_eps']):
            raise RuntimeError('Checkpoint, prompts or cache mismatch')
    norm = LlamaRMSNorm(len(g), eps=eps).to(device=device, dtype=w.dtype).eval()
    norm.weight.copy_(g)
    with np.load(source, allow_pickle=False) as rows:
        q, step = rows['question_id'], rows['shift']
    result = score_rows(h, v, norm, w, ids, eps, q, step, batch)
    result.update(head_sha256=digest, cache_sha256=sha256(cache), source_sha256=sha256(source),
                  token_ids=ids.tolist())
    return result


def main() -> None:
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--score', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start = time.perf_counter()
    if args.score:
        report = score_file(args.model, args.cache, args.score, args.device, args.batch)
        name = 'bridge_minicpm_scores.json'
    else:
        report = extract(args.model, args.cache, args.device, args.batch)
        name = 'bridge_minicpm.json'
    report.update(device=args.device, dtype='float32', batch=args.batch,
                  torch=torch.__version__, python=platform.python_version(),
                  transformers=transformers.__version__, elapsed_s=time.perf_counter() - start,
                  code_sha256=sha256(Path(__file__)))
    if args.device.startswith('cuda'):
        report.update(gpu=torch.cuda.get_device_name(), cuda_peak_bytes=torch.cuda.max_memory_allocated())
    (args.output or RESULTS / name).write_text(json.dumps(report, allow_nan=False) + '\n')
    print({k: v for k, v in report.items() if k == 'audit' or k.endswith('_range') or
           k in ('token_ids', 'elapsed_s', 'v_norm', 'cuda_peak_bytes')})
    if 'base' in report:
        print(report['base']['audit'])


if __name__ == '__main__':
    main()
