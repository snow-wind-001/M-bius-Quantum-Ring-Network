"""Frozen Qwen middlestack intervention for independently permuted ternary requests."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat
from mqr.studies.lagoon_loop import TABLE, TEXTS
from mqr.studies.relay_feedback import Segment, START, LAST

PLAN = TABLE.parents[1] / 'lagoon_loop_three_plan.md'
OUT = TABLE.with_name('lagoon_loop_three.json')
GAIN = 0.85


def scenes() -> list:
    """Keep evaluator-only targets separate from the language API."""
    rng = np.random.default_rng(240031)
    result = []
    for i in range(192):
        groups = rng.permutation(8)[:3]
        anchor = int(rng.integers(2))
        choice = rng.integers(2, 10, size=3)
        old = [TEXTS[k][anchor] for k in groups]
        mapping = rng.permutation(3)
        new = [TEXTS[groups[j]][choice[j]] for j in mapping]
        result.append(dict(old=old, new=new, target=mapping.tolist()))
    return result


def request(new: list[str], old: list[str], row: int, short: bool = False) -> str:
    """Rotate three incoming requests without revealing the matching order."""
    q = new[row:] + new[:row]
    ignore = '' if short else f'Other messages (ignore these):\n"{q[1]}"\n"{q[2]}"\n'
    return (
        f'Current request:\n"{q[0]}"\n{ignore}'
        'Which archived note is about the SAME TOPIC as the current request?\n'
        f'A. {old[0]}\nB. {old[1]}\nC. {old[2]}\nReply only A, B or C.'
    )


def mix(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """[3B,...] and [B,K,3] give [BK,...] at selected ternary controls."""
    b, k, c = weights.shape
    return torch.bmm(weights, x.reshape(b, c, -1)).reshape(b * k, *x.shape[1:])


class Keys:
    def __init__(self, seg: Segment, w: torch.Tensor):
        self.seg, self.w = seg, w

    def update(self, k: torch.Tensor, v: torch.Tensor, layer: int, kwargs: dict) -> tuple:
        return tuple(
            torch.cat((mix(a, self.w), b), -2)
            for a, b in zip(self.seg.prefix[layer], (k, v), strict=True)
        )


def controls(row: torch.Tensor, amplitude: float = GAIN) -> torch.Tensor:
    """Always include the uniform reference, plus requested rows in their actual order."""
    ref = torch.full((len(row), 1, 3), 1 / 3, device=row.device)
    return torch.cat(
        (ref, (1 - amplitude) * ref + amplitude * torch.nn.functional.one_hot(row, 3).float()), 1
    )


class Language:
    @torch.no_grad()
    def __init__(self):
        model, self.tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
        self.tokenizer.padding_side = 'left'
        self.base = model.model
        self.abc = [self.tokenizer.encode(c, add_special_tokens=False) for c in 'ABC']
        if any(len(x) != 1 for x in self.abc):
            raise ValueError('Expected atomic answer labels')
        self.vocab = model.lm_head.weight[[x[0] for x in self.abc]]
        self.tokens = self.prompts = self.pulses = self.kv = 0

    @torch.no_grad()
    def prepare(self, cards: list[tuple], short: bool = False) -> tuple:
        prompts = [
            chat(self.tokenizer, request(new, old, i, short)) for new, old in cards for i in range(3)
        ]
        if any(
            self.tokenizer.encode(p + c) != self.tokenizer.encode(p) + ids
            for p in prompts
            for c, ids in zip('ABC', self.abc)
        ):
            raise ValueError('Answer boundary')
        seg = Segment.build(self.base, self.tokenizer, prompts, LAST)
        for values in (seg.positions, seg.mask):
            if not short and not torch.equal(values, values[::3].repeat_interleave(3, 0)):
                raise ValueError('Candidate contexts not aligned')
        self.kv = max(
            self.kv, sum(a.numel() * a.element_size() for pair in seg.prefix.values() for a in pair)
        )
        self.tokens += int(seg.mask.sum())
        self.prompts += len(prompts)
        return seg, (seg.ref @ self.vocab.T).reshape(-1, 3, 3)

    @torch.no_grad()
    def run(self, seg: Segment, w: torch.Tensor) -> torch.Tensor:
        b, k, _ = w.shape
        x = mix(seg.x, w)[:, None]
        kv = Keys(seg, w)
        mask = seg.mask[::3].repeat_interleave(k, 0)
        pos = seg.positions[::3].repeat_interleave(k, 0)
        rope = self.base.rotary_emb(x, pos)
        for j in range(START, LAST):
            x = self.base.layers[j](
                x, attention_mask=mask, position_ids=pos, past_key_values=kv, position_embeddings=rope
            )
        self.pulses += len(x)
        return (self.base.norm(x)[:, 0] @ self.vocab.T).reshape(b, k, 3)

    @property
    def cost(self) -> dict:
        return dict(
            tokens=self.tokens,
            prompts=self.prompts,
            pulses=self.pulses,
            kv_peak=self.kv,
            peak=torch.cuda.max_memory_allocated(),
        )


def measure() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.8)
    begin = perf_counter()
    engine = Language()
    ready = perf_counter()
    stream = scenes()
    err = 0.0
    size = 4
    for i in range(0, len(stream), size):
        rows = stream[i : i + size]
        cards = [(r['new'], r['old']) for r in rows]
        indexes = torch.arange(3, device='cuda').expand(len(rows), -1)
        seg, direct = engine.prepare(cards)
        active = engine.run(seg, controls(indexes))
        if i == 0:
            ref = engine.run(seg, controls(indexes, 1.0))
            err = float(abs(ref[:, 1:] - direct).max())
            if err > 0.002:
                raise ValueError('Endpoint mismatch')
        del seg
        tmp, clean = engine.prepare(cards, short=True)
        del tmp
        for row, u, v, z in zip(rows, active.tolist(), direct.tolist(), clean.tolist(), strict=True):
            row.update(active=u, direct=v, clean=z)
        if i % 32 == 0:
            print(i, perf_counter() - ready, flush=True)
    result = dict(
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        source=sha256(TABLE.read_bytes()).hexdigest(),
        scenes=stream,
        error=err,
        cost=engine.cost,
        init=ready - begin,
        seconds=perf_counter() - ready,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    OUT.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False) + '\n')
    print(result['cost'], result['error'], result['seconds'])


if __name__ == '__main__':
    measure()
