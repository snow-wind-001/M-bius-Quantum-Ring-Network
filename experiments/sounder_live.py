"""One local student's teaching budget and receipt-only strategy selection."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

from experiments import keel_live, shoal_live
from experiments.sounder_study import LIMITS, ROOT
from mqr.studies.sounder_agent import Selector

HOME = ROOT/'.external/sounder_sessions'


class Tutor(shoal_live.Tutor):
    def __init__(self, seed: int):
        super().__init__(seed)
        self.model = Selector()

    def _begin(self, event: dict, source: shoal_live.LiveSource | None) -> None:
        mode = event['signal']
        if mode == 'test':
            super()._begin(event, source)
            return
        if mode not in {f'train{n}' for n in LIMITS}:
            raise ValueError('请选择判词上限')
        event['signal'] = 'train'
        try:
            super()._begin(event, source)
        finally:
            event['signal'] = mode
        self.model.cap = int(mode[5:])

    def _finish(self) -> None:
        super()._finish()
        if self.turn == 16 and self.remaining == 1 and self.model.pending is None:
            self.stages[-1]['cap'] = 0 if self.testing else self.model.cap

    def state(self) -> dict:
        view = super().state()
        s = self.model
        record = s.record if self.text and not self.testing else None
        return dict(**view, cap=s.cap if self.text and not self.testing else None,
                    locked=record['before'] if record else None, groups=s.credit.tolist(),
                    context=record['context'] if record else None,
                    log_e=s.evidence if record else None)


class Archive(shoal_live.Archive):
    """Use a separate private ledger. Replay does not call Qwen or the Go engine."""

    def __init__(self, path: Path, seed: int, lookup):
        super().__init__(path, seed, lookup)
        if not self.records:
            self.tutor = Tutor(seed)
            self.version = self.pack(self.tutor, [])[:32].hex()

    def replay(self, records: list) -> Tutor:
        events = []
        for j, event in enumerate(records):
            if event['op'] != 'correct':
                events.append(event.copy())
            elif j and records[j-1]['op'] == 'mark':
                events[-1] = dict(op='mark', correct=not events[-1]['correct'])
            else:
                raise ValueError('只能更正刚才的判词')
        tutor = Tutor(self.seed)
        for event in events:
            tutor.apply(event)
        if records and records[-1]['op'] == 'correct':
            tutor.correctable = False
        return tutor


def main() -> None:
    opts = argparse.ArgumentParser()
    opts.add_argument('--name', default='personal')
    opts.add_argument('--port', type=int, default=8826)
    opts.add_argument('--seed', type=int, default=26817)
    opts.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = opts.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}', args.name) or not 1024 <= args.port <= 65535:
        raise ValueError('Invalid ledger name or port')
    HOME.mkdir(parents=True, exist_ok=True)
    source = shoal_live.LiveSource(args.device, False)
    keel_live.HTML = ROOT/'experiments/sounder_tutor.html'
    try:
        keel_live.serve(Archive(HOME/(args.name+'.dat'), args.seed, source), args.port)
    finally:
        source.close()


if __name__ == '__main__':
    main()
