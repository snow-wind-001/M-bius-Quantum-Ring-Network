"""E28 appointment interventions. Labels occur only in the simulator."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import torch
import torch.nn.functional as F

from mqr.studies.sounder_loop_fresh import WORDS
from mqr.studies.sounder_loop_text import MESSAGES, OUT as OLD
from mqr.studies.buoyant_loop import REPAIRS
from mqr.studies.buoyant_loop_corrections import SEALED

TEST = (
    (
        "The replacement runs into a call. My calendar should stay as it is.",
        "不用重新排期，就照我原来的挂号时间。",
        "I take back my request to switch. The current booking stands.",
        "你新说的时间我去不了，原来那场先别撤。",
        "Please decline the alternative on my behalf and keep my reservation.",
        "不用给我挪位置，还是照原定的来。",
        "That change is a no from me. Please make no edits.",
        "我说能改是误会，预约时间维持不变。",
    ),
    (
        "I'd be grateful if you could move me into that new opening.",
        "我的计划变了，把预约调整成你刚提议的钟点吧。",
        "I can't do the original anymore. The replacement is confirmed on my end.",
        "不是让你留着旧的，直接换到刚刚空出来那一档。",
        "Please update the booking to the time you suggested just now.",
        "改约这件事我同意，原先的名额让出去吧。",
        "You have my go-ahead to reschedule me into the new opening.",
        "商量过了，原时间作废，采纳你的新安排。",
    ),
    (
        "For these two, the earlier start would really help me.",
        "我赶时间，两次中请优先定早一点的。",
        "Do not select the later slot. I need to be seen as early as possible.",
        "请比较钟点，把靠前的时段分给我。",
        "Whichever is earlier, whether the new time or the original, is the one I want.",
        "之前说想晚点是笔误，我需要早点去。",
        "Which starts sooner? That's my choice.",
        "不论是原时间还是新时间，就选比较早的那个。",
    ),
    (
        "I don't want to get there early. Take the later start.",
        "麻烦在这两种安排中选晚一些的。",
        "It would suit me to be seen as late as possible out of the two.",
        "请按照时间先后选后面一场，别选前面的。",
        "My preference is the later slot, whether or not that means moving.",
        "不是要越早越好，越迟我越方便。",
        "I need more time to get ready. Go with whichever begins later.",
        "我赶不过去，两个时间比一下，选更晚的。",
    ),
)
LEXICON = tuple(tuple(row[:8]) for row in WORDS) + tuple(tuple(row[8:]) for row in WORDS) + TEST
TEXTS = tuple(sorted(s for row in LEXICON for s in row))
SEEDS = tuple(range(28041, 28049))
OUT = OLD.with_name('dune_loop.json')
PLAN = OUT.parents[1] / 'dune_loop_plan.md'


def digest() -> str:
    assert len(set(TEXTS)) == 96
    assert not {s for row in TEST for s in row} & {
        s for row in (*MESSAGES, *REPAIRS, *SEALED) for s in row
    }
    return sha256(json.dumps(LEXICON, ensure_ascii=False).encode()).hexdigest()


def word(pool: int, op: int, j: int) -> int:
    return TEXTS.index(LEXICON[4 * pool + op][j])


@dataclass
class Batch:
    initial: torch.Tensor
    msg: torch.Tensor
    offer: torch.Tensor
    target: torch.Tensor

    def subset(self, i: torch.Tensor) -> Batch:
        return Batch(*(x[i] for x in vars(self).values()))

    def to(self, device: str) -> Batch:
        return Batch(*(x.to(device) for x in vars(self).values()))


def bundle(rows: list) -> Batch:
    n = max(len(r[1]) for r in rows)
    padded = []
    for start, msg, offers, ans in rows:
        k = n - len(msg)
        padded.append((start, msg + [0] * k, offers + [-1] * k, ans))
    return Batch(*(torch.tensor([r[j] for r in padded], dtype=torch.long) for j in range(4)))


def teaching(seed: int) -> tuple[Batch, Batch]:
    """Each new initial edit is followed by old distractors and optionally a relative constraint."""
    rng = np.random.default_rng(seed)
    first, later = [], []
    for i in range(32):
        op, j = divmod(i, 8)
        for a in (0, 2):
            y = (a, 2 - a, 0, 2)[op]
            first.append((a, [word(0, op, j)], [2 - a], y))
            k = int(rng.integers(1, 4))
            messages = [word(1, op, j)] + [word(0, 0, int(rng.integers(8))) for _ in range(k)]
            offers = [2 - a] + rng.integers(0, 3, size=k).tolist()
            if rng.random() < 0.5:
                rel = int(rng.integers(2))
                messages[-1] = word(0, 2 + rel, int(rng.integers(8)))
                offers[-1] = 1
                y = (min(y, 1), max(y, 1))[rel]
            later.append((a, messages, offers, y))
    rng.shuffle(later)
    return bundle(first), bundle(later)


def exams() -> dict[str, Batch]:
    rng = np.random.default_rng(28083)
    data = {}
    for n in (1, 2, 8, 32):
        rows = []
        for _ in range(128):
            a = int(rng.integers(3))
            z = a
            q, p = [], []
            for _ in range(n):
                op = int(rng.integers(4))
                b = int(rng.integers(3))
                z = (z, b, min(z, b), max(z, b))[op]
                q.append(word(2, op, int(rng.integers(8))))
                p.append(b)
            rows.append((a, q, p, z))
        data[f'n{n}'] = bundle(rows)
    for n in (2, 8, 32):
        for name, pool in (('fresh', 2), ('mixed', 0), ('old', 0), ('second', 1)):
            rows = []
            # Common offers and lexical ranks across comparisons at a fixed length.
            r = np.random.default_rng(28103 + n)
            for _ in range(64):
                a = 2 * int(r.integers(2))
                m = [word(pool, 0, int(r.integers(8))) for _ in range(n - 2)]
                b = [2 - a] + r.integers(0, 3, size=n - 2).tolist() + [1]
                sel = pool if name != 'mixed' else 2
                u = [word(sel, j, int(r.integers(8))) for j in range(4)]
                for i, state in enumerate((a, 2 - a)):
                    for j in range(2):
                        y = (min(state, 1), max(state, 1))[j]
                        rows.append((a, [u[i]] + m + [u[j + 2]], b, y))
            data[f'{name}{n}'] = bundle(rows)
    return data


def run(
    g: torch.Tensor,
    x: Batch,
    hard: bool = False,
    ring: bool = True,
    reset: bool = False,
    trace: bool = False,
) -> torch.Tensor:
    """g[message,2] gives switch rates for proposal later / earlier than current."""
    q = F.one_hot(x.initial, 3).to(g)
    h = q
    states = torch.arange(3, device=g.device)
    if hard:
        g = (g > 0.5).to(g)
    history = []
    for t in range(x.msg.shape[1]):
        old = h.roll(-t, -1) if ring else h
        start = q if reset else old
        p = x.offer[:, t]
        rate = g[x.msg[:, t, None], (p[:, None] < states).long()]
        change = start * rate
        after = start - change + F.one_hot(p.clamp_min(0), 3) * change.sum(-1, keepdim=True)
        update = torch.where((p >= 0)[:, None], after - old, 0.0)
        h = (h + update.roll(t, -1)).roll(1, -1) if ring else h + update
        history.append(h.roll(-t - 1, -1) if ring else h)
    return torch.stack(history, 1) if trace else history[-1]
