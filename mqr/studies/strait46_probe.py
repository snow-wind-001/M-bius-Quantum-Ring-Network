"""Choose one contrastive question for the three possible clock meanings."""
from __future__ import annotations

import numpy as np

from mqr.studies.strait46_student import L, R, Student, require


def time_probabilities(signed: np.ndarray, options: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """[9] signed first gap, [M,9] menu and [3] scope -> [M,3] reply probabilities."""
    require(signed.shape==(9,) and options.ndim==2 and options.shape[1]==9
            and zone.shape==(3,) and zone.min()>=0 and abs(zone.sum()-1)<1.e-10
            and np.isfinite(options).all() and np.isfinite(signed).all(),'invalid menu')
    products = np.tanh(6.*signed)*np.tanh(6.*options)
    return .5+.5*.94**2*(products.reshape(-1,3,3)@zone)


def variation(prob: np.ndarray) -> np.ndarray:
    """Mutual information under a uniform clock prior, in nats."""
    def entropy(p):
        return -p*np.log(p)-(1.-p)*np.log1p(-p)
    return np.maximum(entropy(prob.mean(1))-entropy(prob).mean(1),0.)


class Probe(Student):
    """Use a uniform clock for pricing the second reply only."""

    def choose(self, x: np.ndarray, pts: list, review: int | None = None) -> tuple:
        if review is not None or self.active is None or len(self.cards)!=1:
            return super().choose(x,pts,review)
        require(x.shape==(16,9) and len(set(pts))==16 and self.count<8,'bad menu')
        self.count += 1
        odds = time_probabilities(self.cards[0],x[R]-x[L],self.zone)
        values = variation(odds)
        k = int(values.round(10).argmax())
        a,b = int(L[k]),int(R[k])
        gap = (x[b]-x[a])@self.p
        action = int(gap>1.e-12 or (abs(gap)<=1.e-12 and pts[b]<pts[a]))
        return [a,b],action,True,float(values[k])
