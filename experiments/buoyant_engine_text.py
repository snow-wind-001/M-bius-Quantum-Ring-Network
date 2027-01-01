"""Frozen Qwen3 interpretation of unlabeled commands, independent of the GTP teacher."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat
from experiments.shore_study import DATA, ROOT, digest

PLAN = ROOT / 'analysis/buoyant_engine_text_plan.md'
LOCK = 'e26c315422ba2375184fb814c6a048c377817b34646dbf258127a743097c1108'
OUT = DATA / 'buoyant_engine_text.json'
TEXT = (
    (
        'Choose the move with the higher policy probability.',
        '两手中，选引擎策略概率较高的一手。',
        'Which option does the engine consider more likely to be played?',
        '请下模型认为更可能被采用的那一手。',
    ),
    (
        'Choose the move with the lower policy probability.',
        '两手中，选引擎策略概率较低的一手。',
        'Which option would the engine be less likely to play?',
        '请下模型认为更不可能被采用的那一手。',
    ),
    (
        'Choose the point nearer to the top recommendation.',
        '选择离引擎首选落点更近的交叉点。',
        'Minimize the straight-line distance to the engine’s favorite point.',
        '哪一手与首推位置的直线距离较短？',
    ),
    (
        'Choose the point farther from the top recommendation.',
        '选择离引擎首选落点更远的交叉点。',
        'Maximize the straight-line distance to the engine’s favorite point.',
        '哪一手与首推位置的直线距离较长？',
    ),
)
DESCRIPTIONS = (
    'higher policy probability',
    'lower policy probability',
    'shorter distance to top move',
    'longer distance to top move',
)


def prompt(text: str, rotation: int) -> str:
    choices = [letter + '. ' + DESCRIPTIONS[(j + rotation) % 4] for j, letter in enumerate('ABCD')]
    return (
        'In Go, which objective does this instruction request?\n'
        + text
        + '\n'
        + '\n'.join(choices)
        + '\nReply with one letter only.'
    )


@torch.inference_mode()
def main() -> None:
    if digest(PLAN) != LOCK:
        raise ValueError('changed protocol')
    torch.set_num_threads(2)
    start = perf_counter()
    model, tok = load_frozen(DEFAULT_MODEL, 'cpu')
    tok.padding_side = 'left'
    ids = [tok.encode(t, add_special_tokens=False) for t in 'ABCD']
    if not all(len(x) == 1 for x in ids):
        raise ValueError('expected single-token options')
    weights = model.lm_head.weight[[t[0] for t in ids]]
    totals = 0
    scores = {}
    for text in sorted(s for row in TEXT for s in row):
        encoded = [chat(tok, prompt(text, i)) for i in range(4)]
        data = tok(encoded, padding=True, return_tensors='pt', add_special_tokens=False)
        mask = data.attention_mask
        pos = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
        totals += int(mask.sum())
        h = model.model(**data, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
        values = (h @ weights.T).numpy()
        logits = np.mean([np.roll(v, i) for i, v in enumerate(values)], 0)
        scores[text] = dict(logits=logits.tolist(), raw=values.tolist(), code=int(logits.argmax()))
        print(len(scores), 'of 16', round(perf_counter() - start, 2), flush=True)
    record = dict(
        plan=LOCK,
        prompts=64,
        tokens=totals,
        model=DEFAULT_MODEL.name,
        weights=digest(DEFAULT_MODEL / 'model.safetensors'),
        scores=scores,
        seconds=perf_counter() - start,
    )
    if OUT.exists():
        old = json.loads(OUT.read_text())
        if old['scores'] != scores or old['weights'] != record['weights']:
            raise ValueError('different extraction')
    else:
        OUT.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
