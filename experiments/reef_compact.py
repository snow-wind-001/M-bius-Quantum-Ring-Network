"""Independent streams and new phrasing for selective history and Qwen contrasts."""
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments import reef_study as study
from mqr.studies.reef_agent import Student
from mqr.studies.reef_compact import ARMS, Compact, make_cue
from mqr.studies.reef_extra import UNSEEN
from mqr.studies.reef_words import EXAM

SEEDS = range(29201,29233)
PAPER = 2905000
CACHE = study.OUT/'reef_probes.json'
HIGH = study.OUT/'reef_high.json'
FILE = study.OUT/'reef_compact.json'
SUB = {x:y for a,b in zip(EXAM,UNSEEN) for x,y in zip(a,b)}


def regen_high() -> None:
    import torch
    from experiments.reef_encode import Encoder
    torch.set_num_threads(1)
    a = Encoder()
    rows = {t:a.encode(t) for t in sorted(t for g in UNSEEN for t in g)}
    if HIGH.exists():
        assert rows==json.loads(HIGH.read_bytes())
    else:
        HIGH.write_text(json.dumps(rows,ensure_ascii=False)+'\n')


def inputs() -> dict:
    h = dict(study.inputs(),**json.loads(CACHE.read_bytes())['inputs'])
    for p in (Path(__file__).resolve(),CACHE,HIGH,study.ROOT/'mqr/studies/reef_compact.py'):
        h[str(p.relative_to(study.ROOT))] = sha256(p.read_bytes()).hexdigest()
    assert all(sha256((study.ROOT/f).read_bytes()).hexdigest()==s for f,s in h.items())
    return h


def schedule(seed: int) -> tuple:
    rows,changed,connected = study.schedule(seed)
    return [replace(r,held=SUB[r.held]) for r in rows],changed,connected


@lru_cache(maxsize=2)
def cues(high: bool=False) -> dict:
    if high:
        return dict(study.cues(),**{t:study.Cue(np.array(v),np.array(p))
                    for t,(v,p) in json.loads(HIGH.read_bytes()).items()})
    keys = {t:make_cue(v,p) for t,(v,p) in json.loads(CACHE.read_bytes())['rows'].items()}
    assert len({q.vector.tobytes() for q in keys.values()})==len(keys)==116
    assert all(np.array_equal(q.options,cues(True)[t].options) for t,q in keys.items())
    return keys


def run(job: tuple) -> tuple:
    seed,arm = job
    s = Student() if arm=='high' else Compact(arm)
    return seed,arm,study.run_stream(seed,arm,s,*schedule(seed),cues(arm=='high'),UNSEEN)


if __name__=='__main__':
    cues()
    study.collect(FILE,inputs(),PAPER,SEEDS,ARMS,run,inputs,(('compact','queue'),('compact','table')))
