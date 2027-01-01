"""Read a tactical or temporal field via channels. The text alone does not specify its sign."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments import loom_lens
from experiments.loom_neutral import NEUTRAL
from mqr.studies.loom_shift_words import NEW_TIME, NEW_BOARD, SHIFT
from mqr.studies.tidal_words import ROOT, OUT
from mqr.studies.loom_words import LAGS

FILE, META = OUT/'loom_shift_encode.npz',OUT/'loom_shift_encode.json'
TEMPORAL = (
    ('What number of moves is indicated by this description? Match the exact time lag.\n{}\n',
     tuple(f'{i} moves ago' for i in LAGS)),
    ('这句围棋复盘描述要求回看多少手？请选对应数字。\n{}\n',tuple(f'{i}手前' for i in LAGS)),
)


def lock() -> dict:
    return {str(f.relative_to(ROOT)):sha256(f.read_bytes()).hexdigest() for f in (
        Path(__file__).resolve(),ROOT/'analysis/loom_switch_plan.md', ROOT/'mqr/studies/loom_shift_words.py',
        ROOT/'experiments/loom_lens.py',ROOT/'experiments/loom_neutral.py')}


def channel(e, lines: list, temporal: bool) -> np.ndarray:
    groups = loom_lens.GROUPS
    try:
        if temporal:
            loom_lens.GROUPS = TEMPORAL
        raw = np.concatenate([loom_lens.ask(e,lines[j:j+3]) for j in range(0,len(lines),3)])
    finally:
        loom_lens.GROUPS = groups
    return raw.mean((1,2))


def load() -> np.ndarray:
    info = json.loads(META.read_bytes())
    assert info['hash']==sha256(FILE.read_bytes()).hexdigest() and info['inputs']==lock()
    with np.load(FILE,allow_pickle=False) as z:
        return z['x'].argmax(1)


def main() -> None:
    torch.set_num_threads(1)
    e = loom_lens.Encoder()
    start = perf_counter()
    table = np.zeros((72,6))
    baselines = []
    for j,groups in enumerate((NEW_BOARD,NEW_TIME)):
        words = sorted(w for pool in groups for w in pool)
        y = channel(e,words+list(NEUTRAL),bool(j))
        baselines.append(y[len(words):].mean(0))
        table[[SHIFT.index(w) for w in words]] = y[:len(words)]-baselines[-1]
    if FILE.exists():
        with np.load(FILE,allow_pickle=False) as z:
            np.testing.assert_allclose(table,z['x'],atol=.0002,rtol=.0001)
        np.testing.assert_array_equal(load(),table.argmax(1))
        return
    np.savez_compressed(FILE,x=table,neutral=np.array(baselines))
    info = dict(inputs=lock(),hash=sha256(FILE.read_bytes()).hexdigest(),tokens=e.tokens,
                elapsed=perf_counter()-start,peak=torch.cuda.max_memory_allocated())
    META.write_text(json.dumps(info,allow_nan=False)+'\n')
    print(info)


if __name__=='__main__':
    main()
