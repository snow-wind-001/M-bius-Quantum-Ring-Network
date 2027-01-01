"""Confirm the two interruptions, stable control and independent preferences on a new text deck."""
from __future__ import annotations

from experiments import prism_trial as base
from experiments import prism_language as lang
from mqr.studies.loom_shift_words import NEW_TIME, NEW_BOARD, SHIFT
from mqr.studies.prism_words import TACTIC, HISTORY, DECK
from mqr.studies.prism_threshold import Guarded, RULES

FILE = base.FILE.with_name('prism_confirm.npz')
SEEDS = tuple(range(33201,33233))
MODES = ('guarded','share','evidence','neutral','reset','mild','public10','queue','matched')
WORLDS = ('break','stable','independent')
REMAP = {SHIFT.index(x):DECK.index(y) for old,new in zip(NEW_BOARD+NEW_TIME,TACTIC+HISTORY,strict=True)
         for x,y in zip(old,new,strict=True)}


def lock() -> dict:
    return base.inputs(__file__,lang.META,'analysis/prism_confirm_plan.md',
                       'mqr/studies/prism_threshold.py','analysis/prism_score.py')


def schedule(seed: int, world: str) -> list:
    return [(tuple(REMAP[k] for k in key),w,review) for key,w,review in base.schedule(seed,world)]


def learner(channels, mode: str):
    return Guarded(channels,mode) if mode in RULES else base.learner(channels,mode)


if __name__=='__main__':
    base.trial(FILE, SEEDS, MODES, WORLDS, 330022, lang.load(), lock(), learner, schedule, 4)
