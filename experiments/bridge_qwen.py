"""Unquantized local Qwen3-0.6B baseline, pre-RMSNorm cache and full-vocabulary scoring."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.bridge_minicpm import (
    EVENT_TEXT, RESULTS, ROOT, encode, numerator_vector, range3, score_rows, sha256, token_pair,
)
from experiments.bridge_prompts import QUESTIONS

DEFAULT_MODEL = Path.home() / 'checkpoints/Qwen3-0.6B'
DEFAULT_CACHE = ROOT / '.external/bridge_qwen.npz'


def load_frozen(path: Path, device: str):
    """Load the native local model, with no remote code, no quantizer and no adapters."""
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    config = json.loads((path / 'config.json').read_text())
    if (config.get('model_type') != 'qwen3' or 'quantization_config' in config
            or config['hidden_size'] != 1024 or config['num_hidden_layers'] != 28):
        raise ValueError('Expected an unquantized Qwen3-0.6B model')
    model = Qwen3ForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, dtype=torch.float32,
        attn_implementation='sdpa',
    ).eval().requires_grad_(False).to(device)
    if model.lm_head.bias is not None:
        raise ValueError('Expected a native head without output bias')
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    return model, tokenizer


def head_tensors(path: Path, device: str) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Load the original BF16 head, verifying the checkpoint also stores identical embeddings."""
    import hashlib
    from safetensors import safe_open

    with safe_open(path / 'model.safetensors', framework='pt', device='cpu') as f:
        w = f.get_tensor('lm_head.weight')
        g = f.get_tensor('model.norm.weight')
        if (w.shape != (151936, 1024) or w.dtype != torch.bfloat16 or 'lm_head.bias' in f.keys()
                or not torch.equal(w, f.get_tensor('model.embed_tokens.weight'))):
            raise ValueError('Expected the released, tied Qwen3-0.6B BF16 output tensor')
        digest = hashlib.sha256(memoryview(w.contiguous().view(torch.uint8).numpy())).hexdigest()
        return w.to(device=device, dtype=torch.float32), g.to(device=device, dtype=torch.float32), digest


@torch.inference_mode()
def extract(path: Path, cache: Path, device: str, batch: int) -> dict:
    """Extract event and question activations independently, with no labels or transcript."""
    model, tokenizer = load_frozen(path, device)
    forms, ids = token_pair(tokenizer, QUESTIONS)
    all_tokens = [tuple(tokenizer.encode(text)) for text in QUESTIONS]
    if len(set(all_tokens)) != len(QUESTIONS):
        raise ValueError('Identical tokenized prompts')
    for text in EVENT_TEXT:
        if tokenizer.decode(tokenizer.encode(text), skip_special_tokens=True) != text:
            raise ValueError('Event text changed after tokenization')
    enc = SimpleNamespace(tokenizer=tokenizer, backbone=model.model, device=device)
    q, post = encode(enc, QUESTIONS, batch)
    e, ep = encode(enc, EVENT_TEXT, batch)
    norm = model.model.norm
    eps = float(norm.variance_epsilon)
    torch.testing.assert_close(norm(q), post, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(norm(e), ep, atol=1e-5, rtol=1e-5)
    w, g, digest = head_tensors(path, device)
    if not torch.equal(model.lm_head.weight, w) or not torch.equal(norm.weight, g):
        raise RuntimeError('Runtime output parameters differ from the checkpoint')
    v = numerator_vector(w, g, ids)
    base = score_rows(q, v, norm, w, ids, eps, np.arange(len(q)), np.zeros(len(q)), batch)
    actual = model.lm_head(post)
    post_error = float((actual[:, ids.tolist()].double() -
                        post.double() @ w[ids.tolist()].double().T).abs().max())
    if (not torch.isfinite(e).all() or actual.argmax(1).tolist() != base['argmax']
            or post_error > 1e-3 or base['audit']['max_abs_delta_error'] > 1e-3):
        raise RuntimeError('Qwen3 reconstruction check failed')
    rms = torch.sqrt(q.double().square().mean(1) + eps)
    numerator = q.double() @ v
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, event=e.cpu().numpy().reshape(2, 100, -1),
             event_text=np.asarray(EVENT_TEXT).reshape(2, 100), question=q.cpu().numpy(),
             question_text=np.asarray(QUESTIONS), g=g.cpu().numpy(), v=v.cpu().numpy(), eps=eps,
             token_ids=ids, head_sha256=digest)
    a, b = (set().union(*group) for group in (all_tokens[:12], all_tokens[12:]))
    return dict(head_sha256=digest, token_forms=forms, token_ids=ids.tolist(), eps=eps,
                hidden_size=q.shape[1], vocab_size=len(w), frozen=True, stored_dtype='bfloat16',
                questions=len(q), events=len(e), v_norm=float(v.norm()),
                standard_paraphrase_shared_tokens=[len(a), len(b), len(a & b)],
                last_question_ids=sorted(set(row[-1] for row in all_tokens)),
                each_prompt_one_a_and_b=all(row.count(ids[0]) == row.count(ids[1]) == 1
                                            for row in all_tokens),
                event_rms_range=range3(e.square().mean(1).sqrt()),
                question_rms_range=range3(rms), question_l2_range=range3(q.norm(dim=1)),
                question_postnorm_l2_range=range3(post.norm(dim=1)),
                base_numerator_range=range3(numerator), base_delta_range=range3(numerator / rms),
                direct_postnorm_logits_max_abs_error=post_error, base=base,
                cache_sha256=sha256(cache), model_sha256=sha256(path / 'model.safetensors'),
                config_sha256=sha256(path / 'config.json'),
                tokenizer_sha256=sha256(path / 'tokenizer.json'))


@torch.inference_mode()
def score_file(path: Path, cache: Path, source: Path, device: str, batch: int) -> dict:
    """Evaluate h_q + shift*v/(v.v) using the original Qwen3 norm and entire head."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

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
    norm = Qwen3RMSNorm(len(g), eps=eps).to(device=device, dtype=w.dtype).eval()
    norm.weight.copy_(g)
    with np.load(source, allow_pickle=False) as data:
        q, s = data['question_id'], data['shift']
    result = score_rows(h, v, norm, w, ids, eps, q, s, batch)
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
        name = 'bridge_qwen_scores.json'
    else:
        report = extract(args.model, args.cache, args.device, args.batch)
        name = 'bridge_qwen.json'
    report.update(device=args.device, dtype='float32', batch=args.batch,
                  torch=torch.__version__, python=platform.python_version(),
                  transformers=transformers.__version__, elapsed_s=time.perf_counter() - start,
                  code_sha256=sha256(Path(__file__)),
                  shared_helpers_sha256=sha256(ROOT / 'experiments/bridge_minicpm.py'))
    if args.device.startswith('cuda'):
        report.update(gpu=torch.cuda.get_device_name(), cuda_peak_bytes=torch.cuda.max_memory_allocated())
    (args.output or RESULTS / name).write_text(json.dumps(report, allow_nan=False) + '\n')
    print({k: v for k, v in report.items() if k == 'audit' or k.endswith('_range') or
           k in ('token_ids', 'elapsed_s', 'v_norm', 'cuda_peak_bytes')})
    if 'base' in report:
        print(report['base']['audit'])


if __name__ == '__main__':
    main()
