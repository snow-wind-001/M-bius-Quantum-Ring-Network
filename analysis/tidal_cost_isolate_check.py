"""Exact code-length, receipt and cost audits after entering two additional frames."""
from analysis.tidal_cost_check import verify
from experiments import tidal_cost_isolate as study


if __name__ == '__main__':
    verify(study.FILE, study.ARMS, study.SEEDS, study.PAPER, study.inputs,
           [('isolate', k) for k in ('passive', 'late_isolate', 'random', 'reset')]
           + [('passive', 'late_passive')], study.trial.OUT/'tidal_cost_isolate_check.json')
