"""Replay contract after observing CUDA training is not bitwise deterministic."""
from __future__ import annotations

from typing import Any


def compare(stored: dict, replay: dict) -> dict:
    """Exact scoresheets, source/clean hashes and intervals. Audit floating-point drift."""
    out = dict(raw_score_groups=0, raw_hash_differences=0, differing_floats=0,
               max_abs=0., max_path=None, tolerance=1.e-4)

    def check(a: Any, b: Any, path: str) -> None:
        if isinstance(a, dict):
            if not isinstance(b, dict) or a.keys() != b.keys():
                raise ValueError('Replay keys '+path)
            for key, value in a.items():
                if key in ('times', 'elapsed_s', 'peak'):
                    continue
                if key in ('score_hash', 'scores'):
                    if not isinstance(value,str) or not isinstance(b[key],str):
                        raise ValueError('Expected score fingerprint')
                    out['raw_score_groups'] += 1
                    out['raw_hash_differences'] += int(value != b[key])
                    continue
                if key in ('right', 'flips', 'summary', 'counts', 'contrasts', 'encoding'):
                    if value != b[key]:
                        raise ValueError('Exact comparison failed: '+path+'/'+key)
                else:
                    check(value, b[key], path+'/'+key)
        elif isinstance(a, list):
            if len(a) != len(b):
                raise ValueError('Replay length '+path)
            for j, (x,y) in enumerate(zip(a,b)):
                check(x,y,path+'/'+str(j))
        elif isinstance(a,float):
            delta = abs(a-b)
            if not delta <= out['tolerance']:
                raise ValueError(f'Numerical drift at {path}, abs={delta}')
            if delta > 0.:
                out['differing_floats'] += 1
                if delta > out['max_abs']:
                    out['max_abs'], out['max_path'] = delta, path
        elif a != b:
            raise ValueError('Mismatch at '+path)
    check(stored,replay,'')
    return out
