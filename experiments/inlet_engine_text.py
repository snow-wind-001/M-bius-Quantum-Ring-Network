"""New bilingual commands. Compute frozen CPU margins without labels or C++ judge calls."""
from __future__ import annotations

import json
import torch

from experiments.fjord_engine import DATA, ROOT, digest
from experiments.shore_text import Language, DEFAULT_MODEL

PLAN = ROOT / 'analysis/inlet_engine_plan.md'
LOCK = '9648aaee76c96708a33d0b42f438bd3bc9847efd542d7f964aa7e4302c89b221'
OUT = DATA / 'inlet_engine_text.json'
PAIRS = (
    ('Take whichever candidate lies nearest to the marker.',
     'Take whichever candidate lies farthest from the marker.'),
    ('请落在与标记距离较小的那一处。', '请落在与标记距离较大的那一处。'),
    ('Rule out the option that is farther away.', 'Rule out the option that is closer.'),
    ('请舍弃离目标较远的位置。', '请舍弃离目标较近的位置。'),
    ('Keep the gap to my landmark as small as you can.',
     'Keep the gap to my landmark as wide as you can.'),
    ('我希望你别往离参照更远的地方走。', '我希望你别往离参照更近的地方走。'),
)


def main() -> None:
    if digest(PLAN) != LOCK:
        raise ValueError('Changed protocol')
    torch.set_num_threads(2)
    agent = Language('cpu')
    text = [s for pair in PAIRS for s in pair]
    # Both answer orders are evaluated by the previously validated E19 interface.
    raw = agent.margins(text)
    out = dict(plan=LOCK, model=DEFAULT_MODEL.name,
               parameters=sum(p.numel() for p in agent.model.parameters()),
               margins=dict(zip(text, raw)))
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(out)


if __name__ == '__main__':
    main()
