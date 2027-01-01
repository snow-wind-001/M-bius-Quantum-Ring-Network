"""Review without re-registering a confident existing answer."""
from __future__ import annotations

import numpy as np

from mqr.studies.lagoon_agent import OFF
from mqr.studies.sounder_agent import Selector


def allowance(policy: str, rate: int, count: int, index: int, spent: int) -> int:
    """Available purchases at the start of zero-based lesson index, including carry."""
    if (policy not in ('fixed', 'pool', 'roll') or not 0 <= index < count
            or not 12 <= rate <= 48 or not 0 <= spent <= count * rate):
        raise ValueError('Bad budget')
    if policy == 'fixed':
        cap = rate
    elif policy == 'pool':
        cap = count * rate - spent - 12 * (count - index - 1)
    else:
        cap = min(count, index + 7) * rate - spent
    return min(48, max(0, cap), count * rate - spent)


class Review(Selector):
    """If a credible response already exists, stop without certifying a new one."""

    def begin(self, x: np.ndarray, cap: int = 48) -> None:
        if type(cap) is not int or not 0 <= cap <= 48:
            raise ValueError('Invalid cap')
        super().begin(x, max(cap, 1))
        self.reviewed = False
        self.incumbent = tuple(self.infer(x[None])[0] - OFF)
        self.cap = cap
        if not cap:
            self.finish()

    def receipt(self, correct: bool | None) -> None:
        super().receipt(correct)
        if (correct is not None and not self.settled and self.n >= 3
                and self.mass[self.incumbent] >= .995):
            self.reviewed = True
            self.meter['stand'] += 1
            self.finish()
