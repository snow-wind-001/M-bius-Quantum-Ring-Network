"""Predict a useful set of earlier functions from previous paid evidence only."""
from __future__ import annotations

import numpy as np

from mqr.studies.shore_agent import GAIN, SIZE, Skill, Student


def normalize(weights: np.ndarray) -> np.ndarray:
    return weights/weights.sum(axis=-1,keepdims=True)


class Opinion(Skill):
    def configure(self, opinion: np.ndarray, trust: np.ndarray) -> None:
        self.opinion = opinion
        mix = trust@opinion
        self.log_odds = np.log(mix[:-1]/mix[-1])

    def log_prior(self, count: int) -> np.ndarray:
        return self.log_odds

    def evidence(self) -> np.ndarray:
        """Dimensionless per-expert likelihood relative to a new unstructured function."""
        z = normalize(np.exp(GAIN*(self.wins-self.wins.max(1,keepdims=True))))
        lift = .08+.92*SIZE*z[np.arange(SIZE),self.maps]
        return self.opinion @ np.append(lift.prod(1),1.)


class Routed(Student):
    def __init__(self, rule: str = 'dense'):
        if rule not in ('sparse','dense','recent'):
            raise ValueError('Bad memory selector')
        super().__init__()
        self.rule = rule
        self.logs = np.zeros(4)
        self.usage = {}
        self.trust = []
        self.promoted = set()

    def new_skill(self, archive: list, depth: int) -> Skill:
        if not archive:
            return Skill.begin([],depth)
        if self.rule=='recent':
            return Skill.begin(archive[-8:],depth)
        self.promoted = self.promoted.copy()
        self.usage = self.usage.copy()
        self.trust = self.trust.copy()
        # Count each old name at most once. A switch does not disclose a teacher label.
        for w,_ in archive:
            if w in self.promoted:
                continue
            self.promoted.add(w)
            task = self.book[w]
            if not isinstance(task,Opinion):
                continue
            self.logs = .80*self.logs + np.log(task.evidence())
            self.logs -= self.logs.max()
            probs = task.posterior()[1]
            for path,p in zip(task.source,probs[:-1]):
                for key in path:
                    self.usage[key] = self.usage.get(key,0.)+p
        trust = normalize(np.exp(self.logs))
        self.trust.append(trust.tolist())
        count = len(archive)
        frequency = np.array([self.usage.get(w,0.)+.25 for w,_ in archive])
        recency = np.exp((np.arange(count)-count+1)/4.)
        props = normalize(np.stack([np.ones(count),np.ones(count),frequency,recency]))
        if self.rule=='sparse' and count>8:
            keep = np.argsort(-(trust@props),kind='stable')[:8]
            archive = [archive[i] for i in keep]
            props = normalize(props[:,keep])
        task = Opinion.begin(archive,depth)
        distribution = {w:props[:,i] for i,(w,_) in enumerate(archive)}
        mass = []
        for path in task.source:
            mass.append(np.prod([distribution[w] for w in path],0))
        prior = normalize(np.stack(mass,1))*np.array([0.,.5,.9,.9])[:,None]
        task.configure(np.column_stack((prior,1-prior.sum(1))),trust)
        return task

    def payload(self) -> dict:
        extra = sum(t.opinion.nbytes+t.log_odds.nbytes for t in self.book.values() if isinstance(t,Opinion))
        return dict(**super().payload(),routing=extra+self.logs.nbytes+8*len(self.usage))
