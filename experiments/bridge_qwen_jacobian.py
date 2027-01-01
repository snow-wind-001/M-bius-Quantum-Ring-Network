"""Local Jacobian of one middle-layer feedback step, with autograd and finite differences."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import EVENT_TEXT, RESULTS, sha256
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.bridge_qwen_feedback import (
    FRACTION, INJECT, READ, SEED, WIDTH, intervene, projection, pulse, rotate, update,
)
from mqr.studies.bridge_board import Drill


def jacobian(path: Path, device: str) -> dict:
    """Differentiate h_2 -> h_3 at the first history of the fixed intervention panel."""
    model, tokenizer = load_frozen(path, device)
    p = projection(model.config.hidden_size).to(device)
    history = Drill(SEED).draw()[0]
    texts = [EVENT_TEXT[(i % 2) * 100 + point] for i, point in enumerate(history)]
    prior = torch.zeros((1, WIDTH), device=device)
    for text in texts[:2]:
        read = intervene(model, tokenizer, [text], prior, p, FRACTION)['u']
        prior = update(prior, read, p)
    radius = float(prior.norm())
    if abs(radius - 1) < 0.05:
        raise RuntimeError('Probe too close to the clipping kink')
    tokens = tokenizer([texts[2]], return_tensors='pt').to(device)
    tokens['position_ids'] = tokens['attention_mask'].long().cumsum(1) - 1

    def step(h: torch.Tensor) -> torch.Tensor:
        # One unpadded event. Identical last-token operation to the inference hook.
        captured = []

        def inject(_, args):
            residual = args[0]
            x = residual[:, -1]
            last = x + pulse(x, h, p, FRACTION)
            return (torch.cat([residual[:, :-1], last[:, None]], 1),) + args[1:]

        def read(_, _args, output):
            captured.append(output[:, -1])

        hooks = [model.model.layers[INJECT].register_forward_pre_hook(inject),
                 model.model.layers[READ].register_forward_hook(read)]
        try:
            model.model(**tokens, use_cache=False, return_dict=True)
        finally:
            for hook in hooks:
                hook.remove()
        return update(h, captured[0], p)

    origin = prior.detach().clone().requires_grad_(True)
    post = step(origin)
    ordinary = intervene(model, tokenizer, [texts[2]], prior, p, FRACTION)
    reference = update(prior, ordinary['u'], p)
    forward_error = float((post.detach() - reference).abs().max())
    if forward_error > 1e-6:
        raise RuntimeError('Differentiable step failed to reproduce inference')
    matrix = torch.stack([torch.autograd.grad(post[0, i], origin, retain_graph=i < WIDTH-1)[0][0]
                          for i in range(WIDTH)]).double()
    eye = torch.eye(WIDTH, device=device, dtype=torch.float64)
    fixed = rotate(eye).T
    singular = torch.linalg.svdvals(matrix)
    values = []
    # Independent random direction plus the extremal right singular directions.
    rand = torch.from_numpy(np.random.default_rng(SEED + 1).normal(size=WIDTH)).to(device)
    vh = torch.linalg.svd(matrix, full_matrices=False).Vh
    for name, direction in [('random', rand / rand.norm()), ('max', vh[0]), ('min', vh[-1])]:
        derivative = matrix @ direction
        diffs = []
        for delta in (0.03, 0.01, 0.003):
            perturb = delta * direction.float()[None]
            approx = (step(prior + perturb) - step(prior - perturb))[0].double() / (2 * delta)
            diffs.append(dict(step=delta, relative_l2=float((approx-derivative).norm()/derivative.norm()),
                              derivative_norm=float(approx.norm())))
        values.append(dict(direction=name, exact_norm=float(derivative.norm()),
                           fixed_norm=float((fixed @ direction).norm()), finite=differences(diffs)))
    if any(p.grad is not None or p.requires_grad for p in model.parameters()):
        raise RuntimeError('Unexpected backbone gradient path')
    return dict(history=history.tolist(), text=texts[2], stage=3, seed=SEED, h_norm=radius,
                layers_zero_based=[INJECT, READ], pulse_cap=FRACTION, state_width=WIDTH,
                forward_error=forward_error, fixed_gram_linf=float((fixed.T @ fixed-eye).abs().max()),
                feedback_operator_norm=float(torch.linalg.matrix_norm(matrix-fixed, ord=2)),
                full_gram_operator_error=float(torch.linalg.matrix_norm(matrix.T @ matrix-eye, ord=2)),
                singular_values=singular.tolist(), directional=values)


def differences(rows: list[dict]) -> list[dict]:
    """Check finite-difference agreement while retaining every tested step."""
    if not all(np.isfinite(r['relative_l2']) for r in rows):
        raise FloatingPointError('Nonfinite finite-difference estimate')
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start = time.perf_counter()
    out = jacobian(args.model, args.device)
    out.update(runtime_s=time.perf_counter() - start, code_sha256=sha256(Path(__file__)),
               model_sha256=sha256(args.model / 'model.safetensors'),
               dtype='float32', torch=torch.__version__, device=args.device)
    if args.device.startswith('cuda'):
        out['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
    (RESULTS / 'bridge_qwen_jacobian.json').write_text(json.dumps(out, allow_nan=False) + '\n')
    print({k: v for k, v in out.items() if k != 'singular_values'})


if __name__ == '__main__':
    main()
