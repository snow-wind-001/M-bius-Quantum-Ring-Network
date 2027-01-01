"""E29C. Joint compression, semantic reuse, and uncertainty-aware verification."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter

from experiments import reef_compact as prior
from mqr.studies.reef_stream import ARMS, Stream, shrink

study,UNSEEN,schedule = prior.study,prior.UNSEEN,prior.schedule
SEEDS = range(29301,29333)
PAPER = 2909000
FILE = study.OUT/'reef_stream.json'


def inputs() -> dict:
    h = prior.inputs()
    for p in (Path(__file__).resolve(),study.ROOT/'analysis/reef_stream_plan.md',
              study.ROOT/'mqr/studies/reef_stream.py',study.ROOT/'mqr/studies/reef_cost_compact.py'):
        h[str(p.relative_to(study.ROOT))] = sha256(p.read_bytes()).hexdigest()
    return h


@lru_cache(maxsize=1)
def cues() -> dict:
    keys = {t:shrink(c) for t,c in prior.cues().items()}
    assert len({q.vector.tobytes() for q in keys.values()})==len(keys)
    return keys


def cold(seed: int, tasks: list, keys: dict) -> dict:
    """Fresh student before every lesson including returns. Never reuses prior labels."""
    rows = []
    start = perf_counter()
    for i,t in enumerate(tasks):
        s = Stream()
        s.begin(t.u,t.v,keys[t.text])
        trace,events = [s.guess.best],[]
        hits = sum(study.game(s,t,random.Random(seed*1000+2*i+j),trace,events) for j in range(2))
        s.finish()
        rows.append(dict(i=i,trace=trace,paid=s.paid,code=t.code,hits=hits,
                         action=sha256(bytes(events)).hexdigest()))
    return dict(ledger=rows,clock=[perf_counter()-start])


def run(job: tuple) -> tuple:
    seed,arm = job
    if arm=='fresh':
        return seed,arm,cold(seed,schedule(seed)[0],cues())
    s = Stream(arm)
    return seed,arm,study.run_stream(seed,arm,s,*schedule(seed),
                                     prior.cues() if arm=='quadratic' else cues(),UNSEEN)


if __name__=='__main__':
    study.collect(FILE,inputs(),PAPER,SEEDS,ARMS+('fresh',),run,inputs,
                  (('stream','queue'),('stream','explicit')))
