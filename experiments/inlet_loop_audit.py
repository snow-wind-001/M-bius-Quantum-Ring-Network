"""E23 extra vocabulary and actual intervention path ablations. Never edits the official table."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from experiments.inlet_loop import ALPHA, DEV, SELECTED, Qwen
from mqr.studies.delta_loop import Interface, PairedKeys, interpolate
from mqr.studies.inlet_loop import PAIRS, TABLE, load
from mqr.studies.relay_feedback import START, LAST

PLAN = TABLE.parents[1] / 'inlet_loop_audit_plan.md'
OUT = TABLE.with_name('inlet_loop_audit.json')
MODES = {
    'live': (ALPHA, ALPHA),
    'last': (ALPHA, 0.0),
    'prefix': (0.0, ALPHA),
    'cut': (0.0, 0.0),
    'weaker': (0.55, 0.55),
    'endpoint': (1.0, 1.0),
}


def wording() -> dict:
    fresh = [l.split('. ', 1)[1] for l in PLAN.read_text().splitlines() if l.partition('.')[0].isdigit()]
    official = [s for pair in PAIRS for s in pair]
    known = {s for pair in DEV + PAIRS for s in pair}
    if len(fresh) != 32 or len(set(fresh)) != 32 or known.intersection(fresh):
        raise ValueError('Expected 32 unseen statements')
    return {'official': official, 'extra_en': fresh[:16], 'extra_zh': fresh[16:]}


@torch.no_grad()
def separate(ctx: Interface, level: float, prefix: float) -> torch.Tensor:
    """[N,2] raw logit gap with independently switched last-token and KV injection."""
    seg = ctx.segment
    n = ctx.endpoints.shape[0]
    ix = 2 * torch.arange(n, device=seg.x.device).repeat_interleave(2)
    sign = seg.x.new_tensor([-1.0, 1.0]).repeat(n)
    x = interpolate(seg.x[ix], seg.x[ix + 1], sign * level)[:, None]
    pos = seg.positions[ix]
    kv = PairedKeys(seg.prefix, ix, sign * prefix)
    rope = ctx.base.rotary_emb(x, pos)
    for j in range(START, LAST):
        x = ctx.base.layers[j](
            x,
            attention_mask=seg.mask[ix],
            position_ids=pos,
            past_key_values=kv,
            position_embeddings=rope,
        )
    return (ctx.base.norm(x)[:, 0] @ ctx.axis).reshape(n, 2)


def summary(raw: dict) -> dict:
    averaged = {name: np.mean([r[name] for r in raw.values()], axis=0) for name in (*MODES, 'direct')}
    gaps = {name: 0.5 * (z[:, 1] - z[:, 0]) for name, z in averaged.items()}
    # Labels are used only after measuring all text interventions.
    n = len(gaps['live'])
    goal = np.arange(n) % 2 == 0
    return {
        k: dict(
            both_correct=int(((v > 0) == goal).astype(int)[v != 0].sum()),
            sign_changes=int((np.sign(v) != np.sign(gaps['live'])).sum()),
            mean_abs=float(abs(v).mean()),
            min_abs=float(abs(v).min()),
            raw_correct=int(((averaged[k] > 0) == np.stack((~goal, goal), 1)).sum()),
            score=v.tolist(),
        )
        for k, v in gaps.items()
    }


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    start = perf_counter()
    language = Qwen('BA')
    results = {}
    for name, texts in wording().items():
        raw = {}
        for style in SELECTED:
            ctx = language.prepare(texts, style)
            row = raw[style] = {key: separate(ctx, *g).tolist() for key, g in MODES.items()}
            row['direct'] = ctx.endpoints.tolist()
            del ctx
        stats = summary(raw)
        results[name] = dict(texts=texts, raw=raw, summary=stats)
        print(
            name,
            {
                k: [v['both_correct'], v['raw_correct'], round(v['mean_abs'], 3)]
                for k, v in stats.items()
            },
        )
    source = load()
    original = [source[s]['live'][1] for s in results['official']['texts']]
    err = float(abs(np.subtract(original, results['official']['summary']['live']['score'])).max())
    out = dict(
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        source=sha256(TABLE.read_bytes()).hexdigest(),
        results=results,
        prefix=language.totals,
        peak=torch.cuda.max_memory_allocated(),
        seconds=perf_counter() - start,
        max_error=err,
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=1) + '\n')
    if err > 0.002:
        raise ValueError('Structural replay mismatch')


if __name__ == '__main__':
    main()
