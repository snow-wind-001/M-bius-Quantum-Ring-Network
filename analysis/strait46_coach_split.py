"""Relate historical-source disagreement to clock information on recorded menus."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis import strait46_coach_fork as fork
from experiments.estuary38_coach import check
from mqr.studies import strait46_probe as probe


OUT = fork.OUT.with_name('strait46_coach_split.json')


def bounds(priors: np.ndarray, predictions: np.ndarray) -> tuple:
    """[2,3] source distributions, [M,3] clock-conditioned Bernoulli probabilities."""
    check(priors.shape == (2, 3) and priors.min() >= 0
          and np.abs(priors.sum(1)-1.).max() < 1.e-10, 'invalid source priors')
    check(predictions.ndim == 2 and predictions.shape[1] == 3 and predictions.min() > 0.
          and predictions.max() < 1., 'probabilities must be interior')
    shift = priors[0]-priors[1]
    gap = np.abs(predictions@shift)
    m = predictions.mean(1, keepdims=True)
    div = predictions*np.log(predictions/m)+(1-predictions)*np.log((1-predictions)/(1-m))
    info = np.maximum(div.mean(1), 0.)
    tv = .5*np.abs(shift).sum()*np.ptp(predictions, axis=1)
    quadratic = np.linalg.norm(shift)*np.sqrt(1.5*info)
    check(np.all(gap <= tv+1.e-12) and np.all(gap**2 <= quadratic**2+1.e-12), 'bounds')
    return gap, info, tv, quadratic


def scores() -> dict:
    """No new teacher calls. Compare only predictions available before each second answer."""
    files = (Path(__file__), Path(probe.__file__), Path(fork.__file__), Path(fork.audit.__file__),
             fork.script.OUT, fork.OUT, fork.audit.OUT)
    sources = {p.name: sha256(p.read_bytes()).hexdigest() for p in files}
    raw = json.loads(fork.script.OUT.read_bytes())
    counter = json.loads(fork.OUT.read_bytes())
    check(counter['inputs'] == fork.snapshot(), 'script changed')
    original = json.loads(fork.audit.OUT.read_bytes())
    output, worst = [], 0.
    net = fork.audit.base._predictor()
    check(net.fingerprints == raw['journal']['weights']['more'], 'wrong model')
    for j, lesson in enumerate(original['rows']):
        event = raw['journal']['events'][j]
        decision = event['rows'][1]['decision']
        points, x = fork.audit.menu(net, decision)
        delta = x[probe.R]-x[probe.L]
        first = np.asarray(lesson['signed_deltas'][0])
        zone = np.asarray(lesson['region'])
        priors = np.asarray(lesson['sources'][:2])
        second, probabilities = fork.disagreement(delta, first, priors, zone)
        clock = probe.time_probabilities(first, delta, zone)
        gap, info, tv, quadratic = bounds(priors, clock)
        error = float(np.abs(priors@clock.T-probabilities).max())
        worst = max(worst, error)
        check(error < 1.e-12 and int(gap.round(10).argmax()) == second, 'wrong source gap')
        utility = probe.variation(clock)
        check(np.max(np.abs(utility-info)) < 1.e-12, 'wrong information')
        uniform = int(utility.round(10).argmax())
        a, b = (points.index(i) for i in decision['pair'])
        old = int(np.flatnonzero((probe.L == a) & (probe.R == b))[0])
        if j == fork.INDEX:
            data = counter['probe']
            check((old, second, points) == (data['original'], data['chosen'], data['points']),
                  'different eighth question')
            np.testing.assert_allclose(probabilities, data['probabilities'], rtol=0., atol=1.e-12)

        def describe(k):
            return dict(index=k, pair=[points[probe.L[k]], points[probe.R[k]]],
                        clock=clock[k].tolist(), gap=float(gap[k]), information=float(info[k]),
                        tv=float(tv[k]), quadratic=float(quadratic[k]))

        output.append(dict(lesson=j+1, actual=describe(old), disagreement=describe(second),
                           information=describe(uniform), tied=int((gap.round(10) == gap[second].round(10)).sum())))
    return dict(sources=sources, max_error=worst, comparisons=120*len(output), rows=output)


def main() -> None:
    result = scores()
    if OUT.exists():
        check(result == json.loads(OUT.read_bytes()), 'different gap analysis')
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=1, allow_nan=False)
    print('Reconstruction', result['max_error'], 'Checks', result['comparisons'])
    for r in result['rows']:
        print(r['lesson'], r['tied'], *(r[k]['index'] for k in ('actual', 'disagreement', 'information')))


if __name__ == '__main__':
    main()
