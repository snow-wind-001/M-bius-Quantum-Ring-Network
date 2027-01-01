"""Test the protection wording as an isolated intervention on action-dependent streams."""
from __future__ import annotations

import json

import numpy as np

from experiments.relay_request import (OUT, TEST_LAGS, Arena, ContextSession, features_version,
                                       load_inputs, panel, schedule, study)
from mqr.studies.relay_anchor import ReferenceSession


def main() -> None:
    event, p = load_inputs()
    version = features_version()
    rows = []
    for seed in [7004, *range(7101, 7117)]:
        arena = Arena(seed, event)
        progress, terminal = [panel(arena, TEST_LAGS) for _ in range(2)]
        batches = [[arena.draw((2, 6, 10, 6)[j % 4]) for j in range(8 if a is None else 4)]
                   for _, a in schedule(seed)]
        for name, kind in [('last', ContextSession), ('first', ReferenceSession)]:
            r = study(seed, 'full', True, event, p['cue'], batches, terminal,
                      progress, version, session_type=kind, audit_slots=True)
            if seed == 7004 and name == 'last':
                source = json.loads((OUT/'relay_request.json').read_text())
                orig = next(x for x in source['records'] if x['seed'] == seed and
                            x['prior'] and x['policy'] == 'full')
                if any(r[k] != v for k, v in orig.items()):
                    raise RuntimeError('Diagnostic replay mismatch')
            r['anchor'] = name
            rows.append(r)
    rng = np.random.default_rng(7119)
    ids = np.hstack([rng.choice(np.arange(i, 16, 4), size=(10000, 4)) for i in range(4)])
    stats = {}
    for k in rows[0]['metrics']:
        a, b = np.array([r['metrics'][k] for r in rows[2:]]).reshape(-1, 2).T
        stats[k] = [a.mean(), b.mean(), (b-a).mean(),
                    *np.quantile((b-a)[ids].mean(1), [.025, .975]).tolist()]
    (OUT/'relay_anchor.json').write_text(json.dumps(dict(features=version, summary=stats,
        diagnostic=rows[:2], records=rows[2:]), allow_nan=False, separators=(',', ':'))+'\n')
    print(stats)


if __name__ == '__main__':
    main()
