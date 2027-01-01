"""E26B relation-aware intervention with no access to an operation taxonomy."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.lagoon_loop_three import chat
from experiments.shoal_loop_views import NULLS, calibration, directions, pool
from experiments.sounder_loop_qwen import Scheduler
from mqr.studies.relay_feedback import LAST, Segment
from mqr.studies.sounder_loop_fresh import PLAN, CACHE, digest, texts

LOCK = '412f5893faaf1673aece41d607586002c57a36a719c4ea7a8a6a276f22768a8d'

VIEWS = (
    'Current reservation: {a} slot.\nAlternative just offered: {b} slot.\n'
    'Customer says: "{q}"\nSummarize the final intent of this customer in one word.',
    '有人想调整预约时间。已预约的是 {a}，新方案是 {b}。\n顾客回复：“{q}”\n用一个词概括顾客的最终意图。',
    'One day, two possible times. The new time is the {b} one. The existing time is the {a} one.\n'
    '"{q}"\nShould we keep the appointment or change it? Answer in one word.',
    '新提议的时间相对原预约是 {b}。\n客户说：“{q}”\n判断要不要接受这个提议。只用一个词回答。',
)


class Relative(Scheduler):
    @torch.no_grad()
    def rows(self, items: list[str], check: bool = False) -> tuple[torch.Tensor, float]:
        """Return [batch,views,uniform | internal difference | endpoint difference,1024]."""
        prompts = [
            chat(self.tokenizer, v.format(a=a, b=b, q=q))
            for q in items
            for v in VIEWS
            for a, b in (('earlier', 'later'), ('later', 'earlier'))
        ]
        seg = Segment.build(self.base, self.tokenizer, prompts, LAST)
        for z in (seg.mask, seg.positions):
            if not torch.equal(z[::2], z[1::2]):
                raise ValueError('Misaligned time relations')
        self.tokens += int(seg.mask.sum())
        self.prompts += len(prompts)
        self.kv = max(
            self.kv, sum(t.numel() * t.element_size() for kv in seg.prefix.values() for t in kv)
        )
        n = len(prompts) // 2
        w = torch.tensor([[0.5, 0.5], [0.925, 0.075], [0.075, 0.925]], device='cuda')
        h = self.intervene(seg, w.expand(n, -1, -1))
        direct = seg.ref.reshape(n, 2, -1)
        err = 0.0
        if check:
            exact = self.intervene(seg, torch.eye(2, device='cuda').expand(n, -1, -1))
            err = float((exact - direct).abs().max())
            if err > 0.08:
                raise ValueError('Bad endpoint')
        result = torch.stack((h[:, 0], h[:, 1] - h[:, 2], direct[:, 0] - direct[:, 1]), dim=1)
        return result.reshape(len(items), len(VIEWS), 3, 1024), err

    def measure_many(self, items: list[str]) -> tuple[torch.Tensor, float]:
        blocks = []
        errors = []
        for i in range(0, len(items), 4):
            block, e = self.rows(items[i : i + 4], check=i == 0)
            blocks.append(block)
            errors.append(e)
        return torch.cat(blocks), max(errors)


def extract(neutral: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """No target set direction or moment enters the per-sentence keys."""

    def reorder(z: torch.Tensor) -> torch.Tensor:
        return z.permute(1, 2, 0, 3).reshape(3 * len(VIEWS), len(z), 1024)

    ref = calibration(reorder(neutral))
    _, vectors = directions(reorder(values), ref)
    return pool(vectors.reshape(len(VIEWS), 3, len(values), 1024)).permute(1, 0, 2)


def main() -> None:
    assert digest() == LOCK
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    started = perf_counter()
    model = Relative()
    ready = perf_counter()
    neutral, check = model.measure_many(list(NULLS))
    cost = model.cost
    raw, err = model.measure_many(texts())
    keys = extract(neutral, raw).cpu().tolist()
    result = dict(
        corpus=LOCK,
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        prompts=VIEWS,
        neutral=NULLS,
        init=ready - started,
        seconds=perf_counter() - ready,
        calibration=cost,
        cost=model.cost,
        weights=dict(zip(texts(), keys, strict=True)),
        error=max(check, err),
    )
    CACHE.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False) + '\n')
    print({k: v for k, v in result.items() if k not in ('weights', 'neutral', 'prompts')})


if __name__ == '__main__':
    main()
