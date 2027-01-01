"""Exhaust every admissible single corruption, including changes to adaptive checks."""
from __future__ import annotations

from collections import Counter
import json

from mqr.studies.arc_noise import Resilient
from mqr.studies.arc_certificate import Certified
from mqr.studies.arc_protocol import ALL, REPLY, Network
from mqr.studies.tidal_words import OUT


def simulate(p: int | None, target: int, errors: tuple, repeated: bool) -> tuple:
    learner = Certified(p) if repeated else Resilient(p)
    trace = []
    net = Network()
    def observe(q: int, choice: int) -> bool:
        clean = REPLY[target][q] == choice
        hit = not clean if len(trace) in errors else clean
        trace.append([q, choice, int(hit)])
        return hit
    while (q := learner.next_question()) >= 0:
        assert len(trace) < 48 and not net.publish(0,1,learner)
        chosen = learner.commit(q, (0,1))
        hit = observe(q,chosen)
        if repeated and hit != observe(q,chosen):
            hit = observe(q,chosen)
        learner.grade(hit)
    assert net.publish(0,1,learner)
    return learner.best, trace


def run() -> dict:
    results = {}
    for repeat in (False,True):
        groups = {k: [Counter(),Counter()] for k in ('none','correct','wrong')}
        total = 0
        for p in (None,*range(6)):
            for target in ALL:
                key = 'none' if p is None else 'correct' if target//4 == p else 'wrong'
                pred, trace = simulate(p, target, (), repeat)
                assert pred == target
                groups[key][0][len(trace)] += 1
                for i in range(len(trace)):
                    result, receipt = simulate(p, target, (i,), repeat)
                    assert result == target and len(receipt) > i
                    groups[key][1][len(receipt)] += 1
                    total += 1
        def describe(c: Counter) -> dict:
            return dict(n=sum(c.values()), mean=sum(k*v for k,v in c.items())/sum(c.values()),
                        maximum=max(c), counts=dict(c))
        results['repeat' if repeat else 'adaptive'] = dict(one=total,
            **{k:list(map(describe,v)) for k,v in groups.items()})
    for i in range(1,8):
        pred, trace = simulate(None,0,(0,i),False)
        if pred != 0 and len(trace)>i:
            results['counterexample'] = dict(truth=0, errors=[0,i], result=pred, trace=trace)
            break
    assert 'counterexample' in results
    return results


if __name__ == '__main__':
    path = OUT/'arc_noise.json'
    text = json.dumps(run(),sort_keys=True)+'\n'
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)
    print(text)
