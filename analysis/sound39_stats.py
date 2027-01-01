"""E39. Preserve E38 inference and add paired 2 x 2 effects on the real trajectories."""
from __future__ import annotations

import numpy as np

from analysis import estuary38_stats as e38
from analysis.estuary38_score import gates

ARMS = ('base', 'field', 'risk', 'bank')
# Columns follow ARMS. Interaction is the unscaled difference of conditional differences.
CONTRASTS = {
    'field': (-.5, .5, -.5, .5),
    'risk': (-.5, -.5, .5, .5),
    'interaction': (1., -1., -1., 1.),
    'field_given_base': (-1., 1., 0., 0.),
    'field_given_risk': (0., 0., -1., 1.),
    'risk_given_base': (-1., 0., 1., 0.),
    'risk_given_field': (0., -1., 0., 1.),
}


def _factorial(data: dict, stats: dict) -> dict:
    """Regenerate the E38 draws exactly, retaining four correlated estimates per draw."""
    n, b, draws = stats['students'], stats['openings'], stats['draws']
    rng = np.random.default_rng(stats['seed'])

    def weights(size):
        x = np.ones((draws + 1, size))
        x[1:] = rng.multinomial(size, np.full(size, 1. / size), draws)
        return x

    users, openings = weights(n), weights(b)
    results = {}
    for column, arm in enumerate(ARMS):
        counts = tuple(np.ascontiguousarray(data[arm][k], dtype=float) for k in ('paid', 'hits', 'old'))
        for start in range(0, draws + 1, 64):
            block = slice(start, start + 64)
            cells = e38._cells(counts, openings[block])
            lessons = {k: (users[block, :, None] * v).sum(1) / n for k, v in cells.items()}
            for stage, values in e38._stages(lessons).items():
                values['total'] = values['cost'] * (9 if stage == 'all' else 3)
                if stage not in results:
                    results[stage] = {k: np.empty((draws + 1, len(ARMS))) for k in values}
                for k, v in values.items():
                    results[stage][k][block, column] = v

    # Quantile endpoints are not linear. Form the contrast within each draw first.
    return {effect: {s: {k: e38._interval(x @ coeff) for k, x in row.items()}
                     for s, row in results.items()} for effect, coeff in CONTRASTS.items()}


def summarize(data: dict, draws: int = 2500) -> dict:
    """E38 counts by arm plus paired field, selection and interaction intervals.

    Each arm supplies paid[S,9], hits[S,9,17,B], old[S,9,9,B] with 360 comparisons
    per opening. Other controls share the E38 outputs but never enter the factorial.
    """
    missing = {'solo', *ARMS} - data.keys()
    if missing:
        raise ValueError(f'Missing real arms {sorted(missing)}')
    stats = e38.summarize(data, draws)
    stats['gates'] = gates(stats)
    stats['factorial'] = _factorial(data, stats)
    return stats
