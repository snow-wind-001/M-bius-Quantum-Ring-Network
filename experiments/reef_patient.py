"""Paired follow-up on the price of reviewing non-played alternatives."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from experiments import reef_guided as prior
from mqr.studies.reef_patient import ARMS, Patient

study,UNSEEN,schedule = prior.study,prior.UNSEEN,prior.schedule
SEEDS = range(29501,29533)
PAPER = 2917000
FILE = study.OUT/'reef_patient.json'


def inputs() -> dict:
    h = prior.inputs()
    for p in (Path(__file__).resolve(),study.ROOT/'analysis/reef_patient_plan.md',
              study.ROOT/'mqr/studies/reef_patient.py'):
        h[str(p.relative_to(study.ROOT))] = sha256(p.read_bytes()).hexdigest()
    return h


def run(job: tuple) -> tuple:
    with patch.object(prior,'Guided',Patient):
        return prior.run(job)


if __name__=='__main__':
    study.collect(FILE,inputs(),PAPER,SEEDS,ARMS,run,inputs,(('wait','queue'),))
