"""Per-choice bias calibration, using non-descriptive phrases only."""
from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from experiments.loom_lens import Encoder, ask, OUT, vectors

NEUTRAL = ('棋盘指标','这个位置','围棋','一点棋局信息','a feature','on the board','the quantity in Go','stone placement')
PATH = OUT/'loom_neutral.json'


def data() -> np.ndarray:
    return vectors()-np.array(json.loads(PATH.read_bytes())['bias'])


def main() -> None:
    torch.set_num_threads(1)
    e = Encoder()
    tic = perf_counter()
    bias = np.concatenate([ask(e,list(NEUTRAL[j:j+2])) for j in range(0,len(NEUTRAL),2)]).mean((0,1,2))
    if PATH.exists():
        np.testing.assert_allclose(np.array(json.loads(PATH.read_bytes())['bias']),bias,atol=.0002)
        return
    out = dict(bias=bias.tolist(),tokens=e.tokens,elapsed=perf_counter()-tic,peak=torch.cuda.max_memory_allocated())
    print(out)
    PATH.write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
