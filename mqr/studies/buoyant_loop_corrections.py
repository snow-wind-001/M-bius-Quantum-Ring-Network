"""Exploratory E27B after the direct consolidation run."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import torch

from mqr.studies.buoyant_loop import OUT as INITIAL, REPAIRS, WORDS, MESSAGES, Card, paid, challenges
from mqr.studies.sounder_loop import Episodes

OUT = INITIAL.with_name('buoyant_loop_corrections.json')
PLAN = OUT.parents[1] / 'buoyant_loop_corrections_plan.md'
SEALED = (
    (
        "Sorry for the confusion. Please leave the date and time on my invite untouched.",
        "不劳您换了，咱们就依原预约见。",
        "I cannot accept that opening after all. See you at the usual time.",
        "备用那档我不要了，原来的还请替我留着。",
    ),
    (
        "Don't save my old place. I'll use that vacancy.",
        "给我办一下改期，新提议我没意见。",
        "I thought I'd have to decline. Actually I can take the new booking.",
        "我就不按原先约定来了，换成您方才说的。",
    ),
    (
        "By first I mean earliest by the clock, regardless of when it was offered.",
        "无论是原来定的还是刚才提的，我都要先开始的那次。",
        "Don't put me down for the later one. Let me get this over with early.",
        "下午还得办事，请选两个里面更早的钟点。",
    ),
    (
        "I've changed my mind about going early. Whichever starts later is best.",
        "我不想赶第一场，请选两次里开场晚的。",
        "Compare them in time order. I'll come for the second one.",
        "不是越早越好，我想选当天靠后的一档。",
    ),
)


def signature() -> str:
    assert not {s for row in SEALED for s in row} & {
        s for row in (*WORDS, *MESSAGES, *REPAIRS) for s in row
    }
    return sha256(json.dumps(SEALED, ensure_ascii=False).encode()).hexdigest()


def more() -> list[Card]:
    mapping = {
        a: b for row, alt in zip(REPAIRS, SEALED, strict=True) for a, b in zip(row, alt, strict=True)
    }
    return [replace(r, events=tuple((p, mapping[m]) for p, m in r.events)) for r in challenges(False)]


def curriculum() -> Episodes:
    """Only the responses to the two paid edits are used to group training phrases."""
    x = paid()
    groups = {}
    for i in range(0, 64, 2):
        item = int(x.message[0, i, 0])
        signal = tuple((x.target[0, i : i + 2] == x.proposal[0, i : i + 2, 0]).int().tolist())
        groups.setdefault(signal, []).append(item)
    assert len(groups) == 4
    rng = np.random.default_rng(27022)
    rows = []
    for n in [2, 4, 8, 8] * 8:
        a = 2 * int(rng.integers(2))
        middle = rng.choice(groups[0, 0], size=n - 2).tolist()
        proposals = [2 - a] + rng.integers(0, 3, size=n - 2).tolist() + [1]
        for first in ((0, 0), (1, 1)):
            start = int(rng.choice(groups[first]))
            for final in ((0, 1), (1, 0)):
                last = int(rng.choice(groups[final]))
                rows.append(
                    (a, [start] + middle + [last] + [0] * (8 - n), proposals + [0] * (8 - n), n, -1)
                )
    return Episodes(*(torch.tensor([[r[j] for r in rows]], dtype=torch.long) for j in range(5)))
