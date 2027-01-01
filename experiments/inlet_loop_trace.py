"""Replay actual two-step student traces through uncached continuation layers."""

from __future__ import annotations

import json
from hashlib import sha256
from time import perf_counter
from typing import Protocol

import torch

from mqr.studies.inlet_loop import Live, TABLE, load

SOURCE = TABLE.with_name('inlet_trace.json')
OUT = TABLE.with_name('inlet_loop_trace.json')


class Scorer(Protocol):
    def score(self, text: str, bit: int, mode: str = 'live') -> float: ...


def follow(qwen: Scorer, first: str, second: str, x: list[int], w: list[int]) -> dict:
    """Predict from two texts, three memory bits and the two current direction estimates."""
    if len(x) != 3 or any(b not in (0, 1) for b in x) or len(w) != 2 or any(a not in (-1, 1) for a in w):
        raise ValueError('Need three bits and two signed calibration coefficients')
    from mqr.studies.inlet_agent import chain

    events = []

    class Monitor:
        def score(self, text: str, bit: int, mode: str = 'live') -> float:
            value = qwen.score(text, bit, mode)
            events.append((text, bit, value, mode))
            return value

    start = perf_counter()
    trace = {}
    action = chain((first, second), x, w, 'live', scorer=Monitor(), trace=trace)
    elapsed = perf_counter() - start
    if len(events) != 2:
        raise ValueError('Expected exactly two independent live calls')
    (a, prior, v, how), (b, selected, u, which) = events
    route = int(w[0] * v > 0)
    if (
        (a, b) != (first, second)
        or (how, which) != ('live', 'live')
        or prior != x[2]
        or selected != x[route]
        or trace['route'] != route
        or int(w[1] * u > 0) != action
    ):
        raise ArithmeticError('Language control and the observed address disagree')
    return dict(
        input=prior, first=v, route=route, selected=selected, second=u, action=action, elapsed=elapsed
    )


def verify(qwen: Scorer, traces: list[dict]) -> dict:
    """Keep the recorded outputs and lookup data outside the GPU scoring function."""
    if not traces:
        raise ValueError('Expected at least one episode')
    outputs = [follow(qwen, t['first'], t['second'], t['x'], t['w']) for t in traces]
    saved = load()
    errors = []
    for o, t in zip(outputs, traces, strict=True):
        errors.extend(
            [
                abs(o[name] - saved[t[name]]['live'][o[key]])
                for name, key in (('first', 'input'), ('second', 'selected'))
            ]
        )
    changed = {
        key: sum(o[key] != t[key] for o, t in zip(outputs, traces, strict=True))
        for key in ('route', 'action')
    }
    return dict(
        outputs=outputs,
        changed=changed,
        max_error=max(errors),
        n=len(outputs),
        distinct_texts=len({t[k] for t in traces for k in ('first', 'second')}),
        disagreeing=sum(t['x'][0] != t['x'][1] for t in traces),
    )


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    raw = SOURCE.read_bytes()
    traces = json.loads(raw)
    start = perf_counter()
    qwen = Live()
    ready = perf_counter()
    report = verify(qwen, traces)
    report.update(
        input_digest=sha256(raw).hexdigest(),
        table=sha256(TABLE.read_bytes()).hexdigest(),
        seconds=perf_counter() - ready,
        init=ready - start,
        peak=torch.cuda.max_memory_allocated(),
        stats=qwen.stats,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    OUT.write_text(json.dumps(report, allow_nan=False, indent=1) + '\n')
    print({k: v for k, v in report.items() if k != 'outputs'})
    if report['max_error'] > 0.002 or any(report['changed'].values()):
        raise ArithmeticError('Student trace differs on unrolled replay')


if __name__ == '__main__':
    main()
