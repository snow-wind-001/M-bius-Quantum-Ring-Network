"""Independent full 64-step GPU replay to check finite, cached state interventions."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from experiments.delta_loop import SEEDS, ROOT, digest
from experiments.estuary_loop import layouts
from experiments.estuary_loop_text import Codec, OUT as TEXT
from mqr.studies.estuary_loop import Context

OUT = ROOT / 'analysis/results/estuary_loop_live.json'


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.72)
    data = json.loads(TEXT.read_text())
    codec = Codec()
    decks = layouts(SEEDS[0])
    counts = {'title': 0, 'query': 0}
    discrepancies = []
    flips = []

    def trace(kind, ids, t):
        v = codec.controlled(kind, ids, t)
        counts[kind] += len(v)
        level = np.argmin(abs(np.abs(t[:, None]) - np.array(data['levels'])), axis=1)
        ref = np.sign(t) * np.array(data['tables'][kind]['pulses'])[level, ids]
        discrepancies.append(float(abs(v - ref).max()))
        flips.append(int((np.sign(v) != np.sign(ref)).sum()))
        return v

    probe = Context(data, 'live', trace)
    cache = Context(data, 'live')
    rows = {}
    for name in ('mixed', 'tied'):
        x, k, t, _, _ = [v[:32] for v in decks[name]]
        q = 2 * np.arange(20, 32)[:, None] + t
        start = perf_counter()
        log = []
        h = probe.encode(x, k, log)
        write_s = perf_counter() - start
        v = probe.options(h[None], q)
        query_s = perf_counter() - start - write_s
        start = perf_counter()
        z = cache.encode(x, k)
        u = cache.options(z[None], q)
        cache_s = perf_counter() - start
        rows[name] = dict(
            write_s=write_s,
            query_s=query_s,
            cache_s=cache_s,
            max_state_error=float(abs(h - z).max()),
            diff=int((v != u).sum()),
            gate_high=int(np.array([a[1] for a in log]).sum()),
            total_pulses=int(h.size * 64),
        )
    out = dict(
        codec=digest(TEXT.read_bytes()),
        seed=SEEDS[0],
        rows=rows,
        response_max_error=max(discrepancies),
        polarity_changes=sum(flips),
        calls=counts,
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
    )
    OUT.write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    print(out)
    if sum(flips) or any(v['diff'] or v['max_state_error'] for v in rows.values()):
        raise ValueError('Cache did not reproduce decisions')


if __name__ == '__main__':
    main()
