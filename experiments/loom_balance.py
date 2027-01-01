"""New cohort. A semantic channel name suggests a memory address, never a true preference."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import loom_study as base
from experiments.loom_lens import META
from experiments.loom_neutral import data, PATH
from experiments.loom_pairs import number
from mqr.studies.loom_balance import ARMS, Mix
from mqr.studies.loom_words import CARDS, LAGS
from mqr.studies.tidal_words import ROOT, OUT

SEEDS = tuple(range(32201,32233))
FILE = OUT/'loom_balance.json'
SCORE = OUT/'loom_balance_score.json'


def lock() -> dict:
    return {**base.lock(), **{str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in (
        ROOT/'analysis/loom_balance_plan.md',ROOT/'mqr/studies/loom_balance.py',Path(__file__).resolve(),META,
        PATH, ROOT/'experiments/loom_neutral.py')}}


def encode() -> np.ndarray:
    concepts = data().argmax(1)
    for i,word in enumerate(CARDS):
        n = number(word)
        if n is not None:
            concepts[i] = LAGS.index(n) if n in LAGS else -1
    return concepts


def objects() -> tuple:
    white, _ = base.build()
    return dict(semantic=encode()),white,base.panel(320022,1024)@white


def record(seed: int, world: str, arm: str, quota: list) -> dict:
    students = []
    def make(mode,channels):
        s = Mix(mode,channels)
        students.append(s)
        return s
    row = base.play(seed,world,arm,quota,make)
    s = students[0]
    row.update(loss=s.loss.tolist(),prior=s.transfer,weight=s.weight)
    return row


def run(seed: int) -> dict:
    result = {}
    for world in ('related','unrelated'):
        quota = []
        result[world] = {}
        for name in ARMS:
            row = record(seed,world,name,quota)
            if name=='mix':
                quota = [len(t['curve'])-1 for t in row['lessons']]
            if name=='queue':
                assert row['lessons']==result[world]['mix']['lessons']
            result[world][name] = row
    return result


def main() -> None:
    tic = perf_counter()
    people = []
    with ProcessPoolExecutor(max_workers=3,initializer=base.init,initargs=objects()) as jobs:
        for i,row in enumerate(jobs.map(run,SEEDS)):
            people.append(row)
            if i%4==3:
                print(i+1,perf_counter()-tic)
    base.save(FILE,dict(inputs=lock(),people=people))


if __name__=='__main__':
    main()
