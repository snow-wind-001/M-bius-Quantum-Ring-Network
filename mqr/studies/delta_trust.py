"""Infer the prevalence of reusable tasks using the purchased likelihood of past tasks."""
import numpy as np

from mqr.studies.delta_agent import GAIN, PERM_SCALE, SIZE, permutation
from mqr.studies.delta_focus import Focus, Weighted

RATES = np.array([.01,.1,.5,.9,.99])


class Variable(Weighted):
    def odds(self, lift: np.ndarray) -> np.ndarray:
        return super().odds(lift)*(self.share/(1.-self.share))

    def bayes_factor(self) -> float:
        """Unscaled old-vs-new likelihood ratio, independent of this word's prior share."""
        z = np.exp(GAIN*(self.wins-self.wins.max(1,keepdims=True)))
        row = z/z.sum(1,keepdims=True)
        b = PERM_SCALE*permutation(row)[0]
        lift = .08+.92*SIZE*row[np.arange(SIZE),self.maps]
        return float(super().odds(lift).sum()/(.5*(1.+b)))


class Adaptive(Focus):
    def __init__(self):
        super().__init__()
        self.trust = np.full(len(RATES),1./len(RATES))

    def new_skill(self, archive: list, depth: int) -> Variable:
        # Credit each past word once, before incorporating any label of the new word.
        for w,_ in archive:
            if w not in self.promoted and len(self.book[w].maps):
                likelihood = 1.-RATES+RATES*self.book[w].bayes_factor()
                response = self.trust*likelihood
                self.trust = .85*response/response.sum()+.15/len(RATES)
        t = super().new_skill(archive,depth)
        skill = Variable(t.maps,t.source,t.wins,t.visits,t.receipts)
        skill.proposal = t.proposal
        skill.share = float(self.trust@RATES)
        return skill

    def payload(self) -> dict:
        return dict(**super().payload(),rates=self.trust.nbytes+8*len(self.book))
