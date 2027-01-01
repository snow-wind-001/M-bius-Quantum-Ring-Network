"""Additional sealed, untreated paraphrases, frozen after the second E27 cohort."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from experiments.buoyant_rotate import Reader
from experiments.shoal_loop_views import ViewEncoder
from mqr.studies.buoyant_words import OUT, ROOT

PLAN = ROOT/'analysis/buoyant_guard_plan.md'
EXTRA = OUT/'buoyant_extra.json'
WORDS = (
    (('现在紧贴这个位置的空格共有几个', 'Tally empty vertices one orthogonal step from here'),
     ('黑方在这个点的四邻占了几处', 'Tally our immediate black neighbours'),
     ('拟下之处有几个正邻位让白方占着', 'How many opposing white stones sit one orthogonal step away?'),
     ('黑子下定后看新棋串剩下的不同气点', 'Measure the breathing spaces of the new black chain'),
     ('落下以后这块黑棋总共有多大规模', 'How many stones in total will the move join into a single black string?'),
     ('从这里到棋盘四边的最短格数', 'How far is the closest boundary of the grid?')),
    (('两者取其小', 'Prefer the lesser amount'), ('两者取其大', 'Prefer the greater amount')),
    (('打平时跟着白方最新的落点', 'For a tie play nearer to where White just went'),
     ('打平时跟着黑方最新的落点', 'For a tie play nearer to where Black last went'),
     ('若并列就近取倒序数的第十六个落子', 'If tied favour the location sixteen moves ago'),
     ('若并列就近取倒序数的第三十二个落子', 'If tied favour the location thirty-two moves ago')),
)


def main() -> None:
    torch.set_num_threads(1)
    start = perf_counter()
    encoder = ViewEncoder()
    reader = Reader(encoder.net, encoder.tok)
    items = sorted((s, r) for r, f in enumerate(WORDS) for row in f for s in row)
    keys = {}
    for k in range(0, len(items), 4):
        chunk = items[k:k+4]
        vectors = encoder.encode(tuple(t for t, _ in chunk)).cpu()
        for (t, r), v in zip(chunk, vectors, strict=True):
            keys[t] = dict(vector=v.tolist(), options=reader.predict(r, t)[0])
    EXTRA.write_text(json.dumps(dict(keys=keys, source=sha256(Path(__file__).read_bytes()).hexdigest(),
                                    plan=sha256(PLAN.read_bytes()).hexdigest(),
                                    tokens=encoder.tokens+reader.tokens, seconds=perf_counter()-start),
                                allow_nan=False, ensure_ascii=False)+'\n')
    print(len(keys), encoder.tokens+reader.tokens, perf_counter()-start)


if __name__ == '__main__':
    main()
