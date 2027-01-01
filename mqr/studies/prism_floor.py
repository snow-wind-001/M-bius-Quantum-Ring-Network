"""Only ask the transfer learner to rank probes that respect a cold-start gain floor."""
import numpy as np

from mqr.studies.prism_query import gain


def protected_question(student, deltas: np.ndarray) -> tuple[int,int,float]:
    """Return chosen pair, unconstrained optimum and retained fraction of cold information."""
    if student.pending is None or not student.pending[2] or student.live is None:
        raise ValueError('A purchase is required')
    value = gain(student.live,student.posterior,deltas)
    raw = int(value.argmax())
    if student.active:
        return raw,raw,-1.
    cold = gain([student.live[0]],np.ones(1),deltas)
    allowed = cold>=.9*cold.max()
    i = int(np.where(allowed,value,-np.inf).argmax())
    return i,raw,float(cold[i]/cold.max()) if cold.max()>0. else 1.
