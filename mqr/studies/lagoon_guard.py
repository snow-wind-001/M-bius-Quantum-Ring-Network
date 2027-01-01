"""A zero-output constraint may reserve a previous response even after refusal."""
from __future__ import annotations

import numpy as np

from mqr.studies.lagoon_agent import Student, Readout


def protect(channel: Readout, x: np.ndarray) -> bool:
    """Preserve the present response at x, including its mistakes. No semantic credit."""
    if channel.arm in ('free','nearest'):
        return False
    response = channel.scores(x[None,:])[0]
    proposal = channel.propose(x,int(response.argmax()))
    if proposal is None or proposal[0] is None:
        return False
    u,_,norm = proposal
    v = response/norm if channel.arm=='ridge' else np.zeros_like(response)
    weights = channel.weights.copy()
    n = channel.certified
    channel.commit((u,v,norm),np.full((len(weights),8),1./8),0)
    channel.weights = weights
    channel.certified = n
    if not np.allclose(channel.scores(x[None,:])[0],response,atol=1.e-8,rtol=0.):
        raise ArithmeticError('A zero-effect write changed the output')
    return True


class StudentWithGuard(Student):
    audit_all = True

    def __init__(self, arm: str = 'semantic'):
        super().__init__('semantic' if arm=='legacy' else arm)
        self.guard = arm not in ('legacy','free','nearest')

    def finish(self) -> None:
        reserve = self.guard and not self.settled
        super().finish()
        if reserve:
            for c,x in zip(self.channels,self.active):
                self.meter['constraints'] += int(protect(c,x))
