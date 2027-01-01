"""Frozen Qwen3-0.6B chooses a historical observation and a spatial operator."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / 'analysis/results/berth_text.json'
TIME = (
    ('看现在的局面', '以当前的棋盘为准', '就在眼下这一刻判断', '用此时此刻的盘面'),
    ('退回四手以前', '看四步前的棋盘', '用往前数4手时的局面', '把最后四手棋撤掉再判断'),
    ('用八手前的局面', '倒回八步来看', '在棋谱中往前回退8手', '撤销最后八手再分析'),
)
SPACE = (
    ('只取落点本身的值', '只量这个点上的归属', '只看候选点自己', '仅评价交叉点本身'),
    ('取上下左右邻居的平均值', '看与落点横竖相接的几个点的均值', '取十字方向相邻各点的平均', '看正上正下和左右紧邻处的平均归属'),
    ('取斜对角相邻点的平均值', '看落点四个斜角邻居的均值', '只平均对角线方向紧挨着的点', '求斜向相邻交叉点的平均归属'),
)
CUES = (TIME, SPACE)
OPTIONS = (
    (('选出教练要查看的历史时刻。', ('现在的棋盘','四手前的棋盘','八手前的棋盘')),
     ('Which time does this Go player refer to?', ('current board','4 moves ago','8 moves ago'))),
    (('请选择要测量的具体位置。', ('本点','上下左右邻居的平均值','对角邻居的平均值')),
     ('Which measurement is requested?', ('point itself','mean of horizontal and vertical neighbors','mean of diagonal neighbors'))),
)


def lock() -> dict:
    files = [Path(__file__).resolve(), ROOT/'analysis/berth_text_plan.md', ROOT/'experiments/loom_encode.py',
             ROOT/'experiments/bridge_qwen.py', ROOT/'experiments/relay_consolidate.py']
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in files}


def encode(e, field: int, word: str) -> np.ndarray:
    """Score a single instruction. Every alternative occurs exactly once in each position."""
    from experiments.loom_encode import chat, torch
    lines = []
    for prompt, names in OPTIONS[field]:
        for r in range(3):
            choices = '\n'.join(f'{code}. {names[(i+r)%3]}' for i,code in enumerate('ABC'))
            lines.append(chat(e.tok, f'{prompt}\n{word}\n{choices}\nReply with one letter.'))
    with torch.no_grad():
        batch = e.tok(lines, padding=True, add_special_tokens=False, return_tensors='pt').to(e.device)
        mask = batch.attention_mask
        e.tokens += int(mask.sum())
        pos = (mask.cumsum(1)-1).masked_fill(mask == 0, 0)
        h = e.model.model(**batch, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
        indices = [e.tok.encode(k, add_special_tokens=False) for k in 'ABC']
        assert all(len(ids)==1 for ids in indices)
        y = e.model.lm_head(h)[:, [ids[0] for ids in indices]].cpu().double().numpy().reshape(2,3,3)
        return np.stack([np.roll(y[:,r], r, axis=-1) for r in range(3)], axis=1).mean((0,1))


def load() -> dict:
    x = json.loads(FILE.read_bytes())
    assert x['inputs'] == lock()
    return {text:int(np.argmax(scores)) for text,scores in x['scores'].items()}


def main() -> None:
    from experiments.loom_encode import Encoder, torch
    torch.set_num_threads(1)
    e = Encoder()
    scores = {text:encode(e,j,text).tolist() for j,group in enumerate(CUES)
              for words in group for text in words}
    result = dict(inputs=lock(), scores=scores, tokens=e.tokens,
                  params=sum(p.numel() for p in e.model.parameters()), peak=torch.cuda.max_memory_allocated())
    if FILE.exists():
        old = json.loads(FILE.read_bytes())['scores']
        for k in scores:
            np.testing.assert_allclose(scores[k], old[k], atol=2.e-4, rtol=1.e-4)
            assert np.argmax(scores[k]) == np.argmax(old[k])
    else:
        with FILE.open('x') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    print(load())


if __name__ == '__main__':
    main()
