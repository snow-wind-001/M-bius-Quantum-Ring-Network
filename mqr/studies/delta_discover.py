"""Recover recurrent source usage from the paid evidence of completed skills."""
from __future__ import annotations

import numpy as np

from mqr.studies.delta_agent import GAIN, Learner, SIZE, PERM_SCALE, permutation


class Retrieval(Learner):
    """Only frozen address estimates and prior lesson evidence enter candidate retrieval."""
    def __init__(self, source: dict, k: int = 12):
        super().__init__('guard')
        if not source or k<1:
            raise ValueError('Empty library')
        self.k = k
        self.labels = tuple(source)
        values = np.asarray([v['estimated'] for v in source.values()])
        if (values.shape!=(len(source),SIZE) or values.dtype.kind not in 'iu'
                or values.min()<0 or values.max()>=SIZE):
            raise ValueError('Bad addresses')
        self.library = values.astype(np.uint8)
        self.paths = self.library[:,self.library].transpose(1,0,2).copy()
        self.evidence = []
        self.ranking = []
        self.committed = 0

    def activate(self, name: str, key: np.ndarray) -> None:
        """One pass over new words. Committed vote counts may not change."""
        if name in self.book:
            if name!=self.active or self.committed==len(self.book):
                raise ValueError('This lesson has been frozen')
        elif self.committed!=len(self.book):
            raise ValueError('Commit the current lesson first')
        super().activate(name,key)

    def _scores(self, votes: np.ndarray) -> np.ndarray:
        z = np.exp(GAIN*(votes-votes.max(1,keepdims=True)))
        independent = z/z.sum(1,keepdims=True)
        reference = .5*(1.+PERM_SCALE*permutation(independent)[0])
        factors = .08+.92*SIZE*independent[np.arange(SIZE),self.paths]
        return (factors.prod(2)/reference).astype(np.float32)

    def remember(self, word: str) -> None:
        """Promote a word once, after all of its purchases, before the next word."""
        if word!=self.active or self.pending is not None or len(self.evidence)!=len(self.book)-1:
            raise ValueError('Unclosed or repeated lesson')
        self.evidence.append(self._scores(self.book[word].wins))
        # Each iteration starts at the same pseudocounts. Evidence is not exponentiated six times.
        n = len(self.labels)
        frequency = np.full(n,1./n)
        for _ in range(6):
            count = np.full(n,.03)
            prior = frequency[:,None]*frequency[None,:]
            for matrix in self.evidence:
                w = matrix*prior
                count += (w.sum(1)+w.sum(0))/(1.+w.sum())
            frequency = count/count.sum()
        self.ranking = np.argsort(-frequency,kind='stable')[:self.k].tolist()
        self.committed += 1

    def archive(self) -> list:
        return [(self.labels[j],self.library[j].astype(int)) for j in self.ranking]

    def payload(self) -> dict:
        return dict(**super().payload(),index=self.library.nbytes+self.paths.nbytes,
                    history=sum(a.nbytes for a in self.evidence))


class Transient(Retrieval):
    """Rebuild historical scores on demand. Completed words must remain frozen."""
    def __init__(self, source: dict, k: int = 12):
        super().__init__(source,k)
        self.temporary = 0

    def remember(self, word: str) -> None:
        if word!=self.active or self.pending is not None or self.committed!=len(self.book)-1:
            raise ValueError('Unclosed or repeated lesson')
        try:
            for name,t in self.book.items():
                if name==word:
                    continue
                self.evidence.append(self._scores(t.wins))
            super().remember(word)
            self.temporary = max(self.temporary,sum(a.nbytes for a in self.evidence))
        finally:
            self.evidence.clear()
