"""E21. Prospective full-width probes and sparse retention at fixed query time."""
from __future__ import annotations

from mqr.studies.estuary_scale import Contest, Selective

ARMS = ('full','grow','scan','pin','joint','fifo','alone')


class Explorer(Selective):
    """Scan after an actual negative receipt. Never revise the current episode."""
    def __init__(self, arm: str):
        if arm not in ARMS:
            raise ValueError('Unknown intervention')
        base = 'full' if arm=='full' else 'queue' if arm=='fifo' else 'grow'
        super().__init__(base)
        self.early = arm in ('scan','joint','fifo','alone')
        self.sparse = arm in ('pin','joint','fifo','alone')
        self.ignore_old = arm=='alone'

    def contest(self) -> Contest:
        return Contest(set(),False) if self.ignore_old else super().contest()

    def _change(self, action: str, live: int, allocated: int, name: str) -> None:
        if self.sparse:
            if action=='wake':
                if not self.can_serve(self.routes[name]):
                    raise ArithmeticError('Missing a required timestamp')
                return
            if action=='install':
                return super()._change('compile',8,8,name)
        return super()._change(action,live,allocated,name)

    def settle(self, correct: bool | None) -> dict | None:
        result = super().settle(correct)
        if self.early and correct is False and self.trial is not None and self.state.width<32:
            self._change('scan',self.live,32,self.prospect)
            self.trial.since = 0
        return result
