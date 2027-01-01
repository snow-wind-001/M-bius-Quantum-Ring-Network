"""E28 frozen bilingual instructions, prior to live GTP requests."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from experiments.buoyant_engine_text import DEFAULT_MODEL, DATA, ROOT, chat, digest, load_frozen
from mqr.studies.buoyant_engine import require

PLAN = ROOT / 'analysis/dune_engine_plan.md'
LOCK = '3bc19e50bb2ce6844714138e61ccb6a79be9885f42670f41e7dec0494c4715d6'
OUT = DATA / 'dune_engine_text.json'
TEXT = (
    (
        '选概率高的一手。Pick the higher policy probability.',
        '最大化策略概率。Maximize policy probability.',
        '我想走引擎更可能下的一手。Play the move with greater engine probability.',
        '策略概率越大越好。Prefer a large policy probability.',
    ),
    (
        '选概率低的一手。Pick the lower policy probability.',
        '最小化策略概率。Minimize policy probability.',
        '我想走引擎较少下的一手。Play the move with smaller engine probability.',
        '策略概率越小越好。Prefer a small policy probability.',
    ),
    (
        '选离首选点距离短的。Pick the shorter distance to the top move.',
        '最小化到首推点的距离。Minimize distance to the top move.',
        '请走更靠近首选落点的地方。Play closer to the recommended point.',
        '与最佳点间距越小越好。Prefer a small distance to the engine favorite.',
    ),
    (
        '选离首选点距离长的。Pick the longer distance to the top move.',
        '最大化到首推点的距离。Maximize distance to the top move.',
        '请走更远离首选落点的地方。Play farther from the recommended point.',
        '与最佳点间距越大越好。Prefer a large distance to the engine favorite.',
    ),
)
OPTIONS = (
    '高概率 Higher probability',
    '低概率 Lower probability',
    '近距离 Shorter distance',
    '远距离 Longer distance',
)
NEUTRAL = ('请选一个操作。', 'Pick an operation.')


def prompt(text: str, rotation: int) -> str:
    opts = '\n'.join(a + '. ' + OPTIONS[(j + rotation) % 4] for j, a in enumerate('ABCD'))
    return f'Which operation matches this Go instruction?\n{text}\n{opts}\nReturn the letter only.'


@torch.inference_mode()
def main() -> None:
    require(digest(PLAN) == LOCK, 'plan')
    torch.set_num_threads(3)
    start = perf_counter()
    model, tok = load_frozen(DEFAULT_MODEL, 'cpu')
    tok.padding_side = 'left'
    ids = [tok.encode(t, add_special_tokens=False) for t in 'ABCD']
    require(all(len(x) == 1 for x in ids), 'option tokens')
    weights = model.lm_head.weight[[x[0] for x in ids]]
    keys, totals = {}, 0
    for text in NEUTRAL + tuple(sorted(sum(TEXT, ()))):
        prompts = [chat(tok, prompt(text, j)) for j in range(4)]
        data = tok(prompts, padding=True, return_tensors='pt', add_special_tokens=False)
        mask = data.attention_mask
        totals += int(mask.sum())
        pos = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
        h = model.model(**data, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
        scores = (h @ weights.T).numpy()
        v = np.mean([np.roll(u, i) for i, u in enumerate(scores)], 0)
        keys[text] = dict(raw=scores.tolist(), v=v.tolist())
    offset = np.mean([keys[t]['v'] for t in NEUTRAL], 0)
    for t, row in keys.items():
        row['code'] = int(np.argmax(row['v'] - offset))
    record = dict(
        plan=LOCK,
        model=DEFAULT_MODEL.name,
        weights=digest(DEFAULT_MODEL / 'model.safetensors'),
        seconds=perf_counter() - start,
        prompts=4 * len(keys),
        tokens=totals,
        keys=keys,
    )
    if OUT.exists():
        other = json.loads(OUT.read_text())
        require(other['keys'] == keys and other['weights'] == record['weights'], 'language drift')
    else:
        OUT.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(totals, record['seconds'], [[keys[t]['code'] for t in row] for row in TEXT])


if __name__ == '__main__':
    main()
