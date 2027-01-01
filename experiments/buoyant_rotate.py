"""Balanced option positions and a label-free neutral request for Go command parsing."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat
from mqr.studies.buoyant_words import FIELDS, OUT, ROOT, signature

PATH = OUT/'buoyant_rotate.json'
PLAN = ROOT/'analysis/buoyant_rotate_plan.md'
DESCRIPTIONS = (
    ('number of vacant points immediately adjacent to the proposed move',
     'number of adjacent black stones', 'number of adjacent white stones',
     'liberties of the newly formed group after playing',
     'total number of black stones in the new chain',
     'distance from the closest edge of the board'),
    ('pick the lower value (minimize)', 'pick the higher value (maximize)'),
    ('the latest move, made by White', 'the previous black move, two plies ago',
     'the 16th most recent move', 'the 32nd most recent move'),
)
ROLES = ('quantity to measure', 'preference', 'tiebreak reference move')
NULL = ('Refer to the instruction.', '请参照这条指令。')


class Reader:
    def __init__(self, net, tok):
        self.net, self.tok = net, tok
        tok.padding_side = 'left'
        self.tokens = 0
        self.bias = {}

    @torch.inference_mode()
    def raw(self, r: int, t: str) -> np.ndarray:
        opts = DESCRIPTIONS[r]
        n = len(opts)
        letters = 'ABCDEF'[:n]
        tokens = [self.tok.encode(a, add_special_tokens=False) for a in letters]
        assert all(len(v) == 1 for v in tokens)
        prompts = []
        for k in range(n):
            choices = '\n'.join(f'{a}. {opts[(i+k)%n]}' for i, a in enumerate(letters))
            prompts.append(chat(self.tok, f'Black is next to play in Go. Which {ROLES[r]} is meant by '
                                f'the following request?\n{t}\n{choices}\nReply with one letter only.'))
        data = self.tok(prompts, padding=True, return_tensors='pt', add_special_tokens=False).to(self.net.device)
        mask = data.attention_mask
        self.tokens += int(mask.sum())
        pos = (mask.cumsum(1)-1).masked_fill(mask == 0, 0)
        hidden = self.net.model(**data, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
        scores = self.net.lm_head(hidden)[:, [v[0] for v in tokens]].double().cpu().numpy()
        return np.mean([np.roll(s, k) for k, s in enumerate(scores)], axis=0)

    def predict(self, r: int, text: str) -> tuple:
        if r not in self.bias:
            self.bias[r] = np.mean([self.raw(r, t) for t in NULL], axis=0)
        v = self.raw(r, text)
        def normalize(x):
            w = np.exp(x - x.max())
            return (w/w.sum()).tolist()
        return normalize(v-self.bias[r]), normalize(v)


def main() -> None:
    torch.set_num_threads(1)
    start = perf_counter()
    reader = Reader(*load_frozen(DEFAULT_MODEL, 'cuda'))
    values = {t: reader.predict(r, t) for r, field in enumerate(FIELDS)
              for t in sorted(w for g in field for w in g)}
    result = dict(rows=values, signature=signature(), tokens=reader.tokens,
                  bias=[reader.bias[j].tolist() for j in range(3)], elapsed=perf_counter()-start,
                  source=sha256(Path(__file__).read_bytes()).hexdigest(),
                  plan=sha256(PLAN.read_bytes()).hexdigest())
    PATH.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False)+'\n')
    print(reader.tokens, result['elapsed'])


if __name__ == '__main__':
    main()
