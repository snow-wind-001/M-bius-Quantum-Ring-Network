"""A strong static Qwen option parser with fixed bilingual neutral descriptions."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat
from mqr.studies.buoyant_words import FIELDS, OUT, signature

OPTIONS = (
    ('空邻点个数 / vacant neighbours', '相邻黑子数 / adjacent black stones',
     '相邻白子数 / adjacent white stones', '新棋块气数 / liberties of the new chain',
     '新棋块子数 / number of stones in the new chain', '距最近的边 / nearest edge distance'),
    ('数值小的胜出 / lower is better', '数值大的胜出 / higher is better'),
    ('最近白方一步 / most recent white move', '最近黑方一步 / most recent black move',
     '倒序数第16步 / 16th from last', '倒序数第32步 / 32nd from last'),
)
DIRECT = OUT/'buoyant_native.json'


class Parser:
    def __init__(self, net, tokenizer):
        self.net, self.tokenizer = net, tokenizer
        self.tokenizer.padding_side = 'left'
        self.tokens = 0

    @torch.inference_mode()
    def predict(self, role: int, texts: list[str]) -> list:
        """Average letter logits over forward and reversed option orders."""
        labels = 'ABCDEF'[:len(OPTIONS[role])]
        pieces = [self.tokenizer.encode(x, add_special_tokens=False) for x in labels]
        assert all(len(p) == 1 for p in pieces)
        values = []
        for reverse in (False, True):
            order = OPTIONS[role][::-1] if reverse else OPTIONS[role]
            card = '\n'.join(f'{letter}. {word}' for letter, word in zip(labels, order))
            messages = [chat(self.tokenizer, f'黑方即将在围棋棋盘落子。判断这句话对应哪一项。只回答选项字母。\n'
                             f'{card}\n请求 / Request: {t}') for t in texts]
            data = self.tokenizer(messages, padding=True, add_special_tokens=False,
                                  return_tensors='pt').to(self.net.device)
            mask = data.attention_mask
            pos = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
            self.tokens += int(mask.sum())
            h = self.net.model(**data, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
            scores = self.net.lm_head(h)[:, [p[0] for p in pieces]].double()
            values.append(scores.flip(1) if reverse else scores)
        return torch.stack(values).mean(0).softmax(1).cpu().tolist()


def main() -> None:
    torch.set_num_threads(1)
    start = perf_counter()
    p = Parser(*load_frozen(DEFAULT_MODEL, 'cuda'))
    groups = []
    for r, field in enumerate(FIELDS):
        names = sorted(x for row in field for x in row)
        results = []
        for i in range(0, len(names), 6):
            results.extend(p.predict(r, names[i:i+6]))
        groups.append(dict(zip(names, results, strict=True)))
    data = dict(signature=signature(), source=sha256(Path(__file__).read_bytes()).hexdigest(),
                options=OPTIONS, groups=groups, tokens=p.tokens, seconds=perf_counter() - start)
    DIRECT.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False)+'\n')
    print(p.tokens, data['seconds'])


if __name__ == '__main__':
    main()
