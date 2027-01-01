"""Real Qwen3 internal write-back intervention, with fixed weights and no task labels."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import EVENT_TEXT, RESULTS, last_live, range3, sha256, token_pair
from experiments.bridge_prompts import QUESTIONS
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from mqr.studies.bridge_board import Drill

SEED = 70271
INJECT = 10
READ = 17
WIDTH = 64
FRACTION = 0.05
ARMS = ('off', 'mute_second', 'coupled', 'cut_write')


def projection(dim: int, width: int = WIDTH, seed: int = SEED) -> torch.Tensor:
    """Generate a fixed [dim,width] orthonormal injection basis, independent of all data."""
    if dim < width or width % 2:
        raise ValueError('Expected an even width not exceeding the model dimension')
    rng = np.random.default_rng(seed)
    p, _ = np.linalg.qr(rng.standard_normal((dim, width)))
    return torch.from_numpy(p).float()


def rotate(h: torch.Tensor) -> torch.Tensor:
    """Orthogonal quarter-turn applied to [batch,2*d] memory."""
    u, v = h.chunk(2, dim=1)
    return torch.cat((-v, u), dim=1)


def update(h: torch.Tensor, u: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Read after block 18. Add to the rotated state. No post-update clipping."""
    return rotate(h) + torch.nn.functional.normalize(u @ p, dim=1)


def pulse(x: torch.Tensor, h: torch.Tensor, p: torch.Tensor, fraction: float) -> torch.Tensor:
    """Map [B,K] memory to [B,D] within fraction times the residual L2 norm."""
    if fraction < 0:
        raise ValueError('Expected nonnegative amplitude')
    state = h / h.norm(dim=1, keepdim=True).clamp_min(1.)
    return fraction * x.norm(dim=1, keepdim=True) * (state @ p.T)


@torch.inference_mode()
def intervene(model, tokenizer, texts: list[str], h: torch.Tensor, p: torch.Tensor,
              fraction: float) -> dict[str, torch.Tensor]:
    """Perturb only the last live token at block 11. Preserve standard model outputs."""
    tokens = tokenizer(texts, padding=True, add_special_tokens=True, return_tensors='pt')
    mask = tokens['attention_mask'].to(h.device)
    ids = tokens['input_ids'].to(h.device)
    pos = (mask.long().cumsum(1) - 1).masked_fill(mask == 0, 0)
    store = {}

    def inject(_, args):
        hidden = args[0]
        x = last_live(hidden, mask)
        delta = pulse(x, h, p, fraction)
        result = hidden.clone()
        final = (torch.arange(mask.shape[1], device=h.device) * mask).max(1).values
        result[torch.arange(len(h), device=h.device), final] += delta
        store['delta'] = delta
        store['ratio'] = delta.norm(dim=1) / x.norm(dim=1)
        return (result,) + args[1:]

    def read(_, _args, output):
        store['u'] = last_live(output, mask)

    hooks = [model.model.layers[INJECT].register_forward_pre_hook(inject),
             model.model.layers[READ].register_forward_hook(read)]
    try:
        result = model.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                             use_cache=False, return_dict=True)
    finally:
        for hook in hooks:
            hook.remove()
    store['logits'] = model.lm_head(last_live(result.last_hidden_state, mask))
    if not torch.isfinite(store['logits']).all() or store['ratio'].max() > fraction + 1e-6:
        raise RuntimeError('Invalid injection or native output')
    return store


def native(logits: torch.Tensor, ab: list[int]) -> dict:
    """Full-vocabulary first token and forced-choice outputs, preserving row order."""
    pair = logits[:, ab]
    winner = logits.argmax(1)
    matched = (winner == ab[0]) | (winner == ab[1])
    return dict(argmax=winner.tolist(), native=pair.argmax(1).tolist(),
                delta=(pair[:, 0] - pair[:, 1]).tolist(), full_top1_ab=int(matched.sum()),
                mass=logits.softmax(1)[:, ab].sum(1).tolist())


def compare(a: torch.Tensor, b: torch.Tensor, ab: list[int]) -> dict:
    """Summarize distribution and decision differences on identical displayed texts."""
    full = a.argmax(1) != b.argmax(1)
    pair = a[:, ab].argmax(1) != b[:, ab].argmax(1)
    gain = (a[:, ab[0]] - a[:, ab[1]]) - (b[:, ab[0]] - b[:, ab[1]])
    tv = (a.softmax(1) - b.softmax(1)).abs().sum(1) * 0.5
    return dict(n=len(a), full_flips=int(full.sum()), binary_flips=int(pair.sum()),
                abs_margin_change=range3(gain.abs()), total_variation=range3(tv),
                changed_distribution=int((tv > 1e-6).sum()),
                max_abs_logit_difference=float((a - b).abs().max()))


@torch.inference_mode()
def experiment(path: Path, device: str) -> dict:
    """Perturb the second move only, then expose every arm to the same causal inputs."""
    model, tokenizer = load_frozen(path, device)
    p = projection(model.config.hidden_size).to(device)
    _, pair = token_pair(tokenizer, QUESTIONS[:12])
    ab = pair.tolist()
    histories = Drill(SEED).draw()
    h = {arm: torch.zeros((len(histories), WIDTH), device=device) for arm in ARMS}
    out = dict(seed=SEED, moves=histories.tolist(), layers_zero_based=[INJECT, READ],
               width=WIDTH, fraction=FRACTION, token_ids=ab, steps=[],
               projector_gram_linf=float((p.T @ p - torch.eye(WIDTH, device=device)).abs().max()))
    for t in range(4):
        texts = [EVENT_TEXT[(t % 2) * 100 + i] for i in histories[:, t]]
        responses = {}
        for arm in ARMS:
            active = arm != 'off' and not (t == 1 and arm == 'mute_second')
            visible = intervene(model, tokenizer, texts, h[arm], p, FRACTION if active else 0.)
            responses[arm] = visible
            # At t=2 only, substitute the no-injection read for the write.
            # The forward pass in this arm remains perturbed.
            read = responses['mute_second']['u'] if (arm == 'cut_write' and t == 1) else visible['u']
            h[arm] = update(h[arm], read, p)
        ref, live = responses['mute_second'], responses['coupled']
        same_as = 'coupled' if t == 1 else 'mute_second'
        if not torch.equal(responses['cut_write']['logits'], responses[same_as]['logits']):
            raise RuntimeError('The write intervention unexpectedly changed the current pass')
        if not torch.equal(h['cut_write'], h['mute_second']):
            raise RuntimeError('Broken edge did not restore the next recurrent state')
        out['steps'].append(dict(
            move=t + 1, pulse_ratio=range3(live['ratio']),
            read_change=range3((live['u'] - ref['u']).norm(dim=1)),
            beyond_residual=range3((live['u'] - ref['u'] - live['delta'] + ref['delta']).norm(dim=1)),
            h_change=range3((h['coupled'] - h['mute_second']).norm(dim=1)),
            cut_h_error=float((h['cut_write'] - h['mute_second']).abs().max()),
            immediate=compare(live['logits'], ref['logits'], ab),
            cut_vs_muted=compare(responses['cut_write']['logits'], ref['logits'], ab)))
    # Ask each of the 12 standard questions after every history. No target enters this run.
    queries = [q for q in QUESTIONS[:12] for _ in histories]
    logits = {}
    direct_error = 0.
    causal_error = 0.
    for arm in ARMS:
        rows = []
        for start in range(0, len(queries), len(histories)):
            texts = queries[start:start + len(histories)]
            res = intervene(model, tokenizer, texts, h[arm], p, 0. if arm == 'off' else FRACTION)
            if arm == 'off':
                x = tokenizer(texts, padding=True, return_tensors='pt').to(device)
                mask = x['attention_mask']
                x['position_ids'] = (mask.long().cumsum(1) - 1).masked_fill(mask == 0, 0)
                original = model.lm_head(last_live(
                    model.model(**x, use_cache=False).last_hidden_state, mask))
                direct_error = max(direct_error, float((original - res['logits']).abs().max()))
                causal = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1]
                causal_error = max(causal_error, float((causal - res['logits']).abs().max()))
            rows.append(res['logits'])
        logits[arm] = torch.cat(rows)
    print('Zero injection errors (same graph, causal LM), edge error',
          direct_error, causal_error, float((logits['mute_second'] - logits['cut_write']).abs().max()))
    if direct_error > 1e-5 or not torch.equal(logits['mute_second'], logits['cut_write']):
        raise RuntimeError('Zero injection or edge restoration failed')
    out['no_hook_max_logit_error'] = direct_error
    out['causal_lm_max_logit_error'] = causal_error
    out['questions'] = {arm: native(values, ab) for arm, values in logits.items()}
    for arm, ref in [('coupled', 'mute_second'), ('cut_write', 'mute_second'), ('coupled', 'off')]:
        out[arm + '_vs_' + ref] = compare(logits[arm], logits[ref], ab)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start = time.perf_counter()
    out = experiment(args.model, args.device)
    out.update(runtime_s=time.perf_counter() - start, code_sha256=sha256(Path(__file__)),
               model_sha256=sha256(args.model / 'model.safetensors'),
               dtype='float32', torch=torch.__version__, device=args.device)
    if args.device.startswith('cuda'):
        out['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
    (RESULTS / 'bridge_qwen_feedback.json').write_text(json.dumps(out, allow_nan=False) + '\n')
    print({k: v for k, v in out.items() if k not in ('steps', 'questions', 'moves')})
    print([r['h_change'] for r in out['steps']])


if __name__ == '__main__':
    main()
