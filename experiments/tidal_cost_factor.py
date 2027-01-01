"""Repair only the reset policy and separate exact recognition from shared language updates."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from experiments import tidal_cost_isolate as study
from mqr.studies import tidal_cost_isolate as core
from mqr.studies.tidal_cost_isolate import Examiner
from mqr.studies.tidal_cost_orbits import packed_table

SEEDS, PAPER = study.SEEDS, study.PAPER
ARMS = ('reset', 'fixed', 'fixed_reset', 'packed')
FILE = study.trial.OUT/'tidal_cost_factor.json'


def inputs() -> dict:
    paths = [Path(__file__).resolve(), study.trial.ROOT/'analysis/tidal_cost_factor_plan.md', study.FILE,
             study.trial.ROOT/'mqr/studies/tidal_cost_orbits.py']
    return dict(study.inputs(), **{
        str(p.relative_to(study.trial.ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths})


class LocalArchive(Examiner):
    """Keep the Local class's regular composition rule also in the reset control."""

    def __init__(self, arm: str, worlds: dict | None):
        super().__init__(arm, worlds)
        self.policy = 'island'


class Fixed(LocalArchive):
    def activate(self, u: str) -> None:
        super().activate(u)
        self.memory.mode = 'frozen'


def run(job: tuple[int, str]) -> tuple:
    seed, arm = job
    model = Fixed if arm.startswith('fixed') else LocalArchive
    mode = 'reset' if arm.endswith('reset') else 'isolate'
    tables = packed_table if arm == 'packed' else core.table
    with patch.object(study, 'Examiner', model), patch.object(core, 'table', tables):
        _, _, row = study.run((seed, mode))
    return seed, arm, row


if __name__ == '__main__':
    study.table()
    packed_table()
    study.trial.collect(FILE, SEEDS, PAPER, ARMS, run, inputs)
