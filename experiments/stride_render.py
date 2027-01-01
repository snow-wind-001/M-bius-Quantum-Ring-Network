"""Secondary E11 renderer. Try a fixed grid on the actual frozen head without teaching data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, numerator_vector, score_rows, sha256
from experiments.bridge_qwen import DEFAULT_MODEL, head_tensors
from experiments.stride_encode import REPORT as PRIMARY, RESIDUALS
from mqr.studies.stride_language import CACHE, corpus

MULTIPLIERS = (1., 1.25, 1.5, 2., 3., 4., 6., 8.)
REPORT = RESULTS/'stride_render.json'


def calibrate(bias: np.ndarray, ids: np.ndarray, evaluate: Callable[[np.ndarray, np.ndarray], dict],
              baseline: dict) -> dict:
    """Select the first full-vocabulary hit per signed residual. Never move the zero column."""
    if (bias.ndim != 1 or not len(bias) or not (np.abs(bias) < 1.).all()
            or ids.shape != (2,) or ids[0] == ids[1]):
        raise ValueError('Invalid question bias or A/B token IDs')
    n = len(bias)
    index = np.repeat(np.arange(n), 3)
    residual = np.tile(RESIDUALS, n)
    expected = np.where(bias[index]+residual >= 0, 1, -1)
    table = {k:np.empty(3*n, dtype=int if k in ('top', 'forced', 'top_sign') else float)
             for k in ('top', 'forced', 'top_sign', 'mass', 'delta', 'analytic')}
    attempts = np.zeros(3*n, dtype=int)
    scale = np.ones(3*n)
    pending = np.arange(3*n)
    trace = []
    for mult in MULTIPLIERS:
        if not len(pending):
            break
        requested = expected[pending]
        raw = evaluate(index[pending], mult*residual[pending])
        ab = np.asarray(raw['native'])
        delta = np.asarray(raw['delta'])
        analytic = np.asarray(raw['analytic_delta'])
        top = np.asarray(raw['argmax'])
        mass = np.asarray(raw['mass'])
        if (any(x.shape != pending.shape for x in (ab, delta, analytic, top, mass))
                or not np.isfinite(delta+analytic+mass).all() or not np.isin(ab, [0, 1]).all()
                or np.any(delta == 0) or np.max(np.abs(delta-analytic)) > 1e-3
                or not np.array_equal(np.where(delta > 0, 0, 1), ab)):
            raise ArithmeticError('Invalid full-head result')
        forced = np.where(ab == 0, 1, -1)
        if not np.array_equal(forced, requested):
            raise ArithmeticError('Rendering changed an A/B action')
        pref = np.where(top == ids[0], 1, np.where(top == ids[1], -1, 0))
        if np.any((pref != 0) & (pref != forced)):
            raise ArithmeticError('Full winner contradicts its own A/B argmax')
        if mult == 1.:
            for key, value in (('top', top), ('forced', forced), ('top_sign', pref)):
                if not np.array_equal(value.reshape(n, 3), np.asarray(baseline[key])):
                    raise ValueError('Primary rendering could not be reproduced')
        for key, x in (('top', top), ('forced', forced), ('top_sign', pref),
                       ('delta', delta), ('analytic', analytic), ('mass', mass)):
            table[key][pending] = x
        attempts[pending] += 1
        scale[pending] = mult
        active = (residual[pending] != 0)
        miss = pref != requested
        trace.append(dict(multiplier=mult, n=len(pending), indices=pending.tolist(),
                          top=top.tolist(), forced=forced.tolist(), delta=delta.tolist(),
                          max_abs_error=float(np.max(np.abs(delta-analytic))),
                          next_count=int((miss & active).sum())))
        pending = pending[active & miss]
    table['hit'] = table['forced'] == table['top_sign']
    return dict(native={key:x.reshape(n, 3).tolist() for key,x in table.items()},
                multipliers=scale.reshape(n, 3).tolist(), attempts=attempts.reshape(n, 3).tolist(),
                unresolved_signed=pending.tolist(), trace=trace, evaluations=int(attempts.sum()))


@torch.inference_mode()
def main() -> None:
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    primary = json.loads(PRIMARY.read_text())
    if (sha256(CACHE) != primary['cache'] or primary['text'] != corpus()
            or primary['residuals'] != list(RESIDUALS)
            or sha256(DEFAULT_MODEL/'model.safetensors') != primary['files']['model.safetensors']):
        raise ValueError('Changed model, prompts or frozen features')
    head, gain, signature = head_tensors(DEFAULT_MODEL, 'cuda')
    with np.load(CACHE, allow_pickle=False) as cache:
        eps, ids = float(cache['eps']), cache['token_ids']
        scale, bias = cache['scale'], cache['bias']
        h = torch.as_tensor(cache['question'].astype(float), device=head.device)
        v = numerator_vector(head, gain, ids)
        np.testing.assert_array_equal(cache['v'], v.cpu().numpy())
        np.testing.assert_array_equal(primary['bias'], bias)
        np.testing.assert_array_equal(primary['ids'], ids)
        np.testing.assert_allclose(cache['question'].astype(float) @ cache['v'], bias*scale,
                                   rtol=0, atol=1e-12)
    if eps != json.loads((DEFAULT_MODEL/'config.json').read_text())['rms_norm_eps']:
        raise ValueError('Mismatched normalization')
    norm = Qwen3RMSNorm(len(gain), eps=eps).to(device=head.device, dtype=head.dtype).eval()
    norm.weight.copy_(gain)

    def evaluate(index: np.ndarray, shift: np.ndarray) -> dict:
        return score_rows(h, v, norm, head, ids, eps, index, scale[index]*shift, 135)

    result = calibrate(bias, ids, evaluate, primary['native'])
    table = result['native']
    np.testing.assert_array_equal(table['forced'], primary['native']['forced'])
    files = [Path(__file__).resolve(), CACHE, PRIMARY, ROOT/'experiments/stride_encode.py',
             ROOT/'experiments/bridge_qwen.py', ROOT/'experiments/bridge_minicpm.py',
             ROOT/'mqr/studies/stride_language.py']
    report = dict(**result, grid=MULTIPLIERS, head_sha256=signature, vocabulary=len(head),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  sources={str(p.relative_to(ROOT)):sha256(p) for p in files},
                  **{k:primary[k] for k in ('families','names','pairs','size','residuals','ids','model')})
    REPORT.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print('Evaluations', result['evaluations'], 'unresolved signed', result['unresolved_signed'])
    print('Grid steps', [(row['multiplier'],row['n']) for row in result['trace']])
    print('Winners per form', np.asarray(table['hit']).reshape(3, 45, 3).sum(1))


if __name__ == '__main__':
    main()
