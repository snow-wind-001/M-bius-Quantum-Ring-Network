"""Measure native and intervened Qwen responses without board actions, labels or users."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.delta_loop import ROOT, digest, phrases
from experiments.jetty_stream import HEADERS, MAPPING
from experiments.relay_consolidate import chat
from mqr.studies.delta_loop import Interface
from mqr.studies.jetty_loop import Text

PLAN = ROOT / 'analysis/estuary_loop_plan.md'
OUT = ROOT / 'analysis/results/estuary_loop_text.json'
LEVELS = (0.35, 0.90)


def labels(plan=PLAN) -> tuple:
    items = [s.split('. ', 1)[1] for s in plan.read_text().splitlines() if s.partition('.')[0].isdigit()]
    if len(items) != 24 or any(s.count('{}') != 2 for s in items[12:]):
        raise ValueError('Unrecognized probe list')
    return HEADERS + tuple(items[:12]), tuple(phrases()[:20] + items[12:])


def prompts(tokenizer, headers: tuple, commands: tuple, clarify: bool = False) -> tuple:
    status = 'Use its status now. Ignore obsolete status and deceptive appearances. ' if clarify else ''
    final = 'Use the current decision. Ignore discarded intentions. ' if clarify else ''
    titles = [
        chat(
            tokenizer,
            f'Subject line: "{s}"\n{status}Which description best matches this message?\n'
            f'A. {a}\nB. {b}\nReply only A or B.',
        )
        for s in headers
        for a, b in (HEADERS[:2], HEADERS[:2][::-1])
    ]
    query = [
        chat(
            tokenizer,
            f'Instruction: "{s}"\n{final}Which color should be selected?\n'
            f'A. {a}\nB. {b}\nReply only A or B.',
        )
        for s in commands
        for a, b in [('blue', 'red'), ('red', 'blue')]
    ]
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in 'AB']
    if any(len(i) != 1 for i in ids):
        raise ValueError('Atomic labels needed')
    ids = [i[0] for i in ids]
    if any(
        tokenizer.encode(p + c) != tokenizer.encode(p) + [i]
        for p in titles + query
        for i, c in zip(ids, 'AB')
    ):
        raise ValueError('Answer boundary mismatch')
    return titles, query, ids


class Codec:
    @torch.no_grad()
    def __init__(self, plan=PLAN, clarify: bool = False):
        self.plan = plan
        start = perf_counter()
        model, tok = load_frozen(DEFAULT_MODEL, 'cuda')
        self.headers, self.words = labels(plan)
        self.commands = tuple(
            w.format(a, b) for w in self.words for a, b in [('blue', 'red'), ('red', 'blue')]
        )
        text = Text.encode(model, tok, self.headers, MAPPING, self.commands)
        self.hidden = text.diagnostics
        rows = prompts(tok, self.headers, self.commands, clarify)
        torch.cuda.synchronize()
        self.elapsed = perf_counter() - start
        self.interfaces, self.log = {}, {}
        del text
        self.chunk = 16 if clarify else 32
        self.groups = ('query', 'second', 'third', 'fourth')[: len(rows[1]) // (2 * self.chunk)]
        segments = [
            (name, rows[1][2 * j * self.chunk : 2 * (j + 1) * self.chunk])
            for j, name in enumerate(self.groups)
        ]
        for k, p in [('title', rows[0]), *segments]:
            t = perf_counter()
            x = self.interfaces[k] = Interface.create(model, tok, p, rows[2])
            if k == 'title':
                # One header at a time. Never pair the two true types at inference.
                v = (x.segment.ref @ x.axis).reshape(-1, 2)
                x.endpoints = 0.5 * (v[:, 0] - v[:, 1])
            torch.cuda.synchronize()
            self.log[k] = dict(
                prompts=len(p),
                tokens=int(x.segment.mask.sum()),
                seconds=perf_counter() - t,
                kv_bytes=sum(y.numel() * y.element_size() for z in x.segment.prefix.values() for y in z),
            )

    @torch.no_grad()
    def controlled(self, kind: str, i: np.ndarray, level: np.ndarray) -> np.ndarray:
        if kind == 'query' and (i >= self.chunk).any():
            out = np.empty(len(i))
            for j, part in enumerate(self.groups):
                mask = i // self.chunk == j
                if mask.any():
                    out[mask] = self.controlled(part, i[mask] - j * self.chunk, level[mask])
            return out
        x = self.interfaces[kind]
        idx = torch.tensor(i, device='cuda', dtype=torch.long)
        t = torch.tensor(level, device='cuda', dtype=torch.float)
        if kind != 'title':
            out = x.response(idx, t)
        else:
            a, b = x.pulse(idx.repeat(2), torch.cat((t, -t))).chunk(2)
            out = 0.5 * (a - b)
        return out.cpu().numpy().astype(float)

    def record(self) -> dict:
        tables = {}
        for k in ('title', 'query'):
            x = self.interfaces[k]
            t = perf_counter()
            ref = x.endpoints.cpu().numpy().astype(float)
            if k == 'query':
                ref = np.concatenate(
                    [self.interfaces[name].endpoints.cpu().numpy().astype(float) for name in self.groups]
                )
            idx = np.arange(len(ref))
            effects = np.stack([self.controlled(k, idx, np.full(len(ref), v)) for v in (*LEVELS, 1.0)])
            err = abs(effects[-1] - ref).max()
            if err > 0.002 or not np.isfinite(effects).all():
                raise ArithmeticError('Intervention failed')
            tables[k] = dict(
                native=ref.tolist(), pulses=effects[:2].tolist(), error=err, seconds=perf_counter() - t
            )
        return dict(
            plan=digest(self.plan.read_bytes()),
            headers=self.headers,
            commands=self.commands,
            templates=self.words,
            levels=LEVELS,
            tables=tables,
            hidden=self.hidden,
            cost=self.log,
            initial=self.elapsed,
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        )


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.72)
    d = Codec().record()
    OUT.write_text(json.dumps(d, allow_nan=False, indent=1) + '\n')
    print(d['peak'], d['reserved'], d['cost'])


if __name__ == '__main__':
    main()
