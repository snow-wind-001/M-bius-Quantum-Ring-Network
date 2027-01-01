"""Post-hoc repeated-person analysis. Both fitted maps and both clocks are fixed."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from experiments.shore_human import (
    Group, KINDS, OUT as FIRST, ROOT, after_first, checked, evaluate, features,
    interval, organize, partitions, source, star_distribution,
)
from experiments.shore_human_later import (
    OUT as SECOND, crossed, next_block, predict, prepared, static_features,
)

PLAN = ROOT/'analysis/shore_human_check_plan.md'
LOCK = '8a81ec89a1fe6b706bdb562cf0489d699d1c90631e63cac8fc91624c918cf015'
OUT = ROOT/'analysis/results/shore_human_check.json'


def paired(primary: Group, later: Group) -> Group:
    """Keep only people in the later assessment, preserving their original query orientation."""
    lookup = {u: j for j, u in enumerate(primary.ids())}
    index = np.array([lookup[u] for u in later.ids()])
    first = Group([block[index] for block in primary.rows], primary.orientation[index], [])
    checked(np.array_equal(first.ids(), later.ids()) and
            (first.rows[-1][:, -1, 3] < later.rows[0][:, 0, 3]).all(), 'matched participants')
    return first


def diagnostics(loss: dict, prices: dict) -> dict:
    return dict(transfer=(loss['full']-loss['fresh']).mean(1),
                gate=(loss['full']-loss['cut']).mean(1),
                **{label: loss['full'][:, n]-loss[label][:, -1] for label, n in prices.items()})


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'analysis plan')
    r, genres = source()
    early = partitions(r, 1000, 2400)[0]
    users = partitions(r)[1]
    later = organize([next_block(u) for u in users], 19231)
    primary = organize([after_first(u) for u in users], 19132)
    earlier = paired(primary, later)
    _, counts, x, _ = features(early, genres)
    initial = star_distribution(early, len(genres))[0]
    z, uniform = static_features(early, genres)
    first, second = json.loads(FIRST.read_bytes()), json.loads(SECOND.read_bytes())
    weights = np.random.default_rng(19333).multinomial(
        later.n, np.full(later.n, 1./later.n), size=5000)/later.n
    out = dict(plan=LOCK, users=later.n)
    for k in KINDS:
        original = {a: np.array(v) for a, v in first[k]['coefficients'].items()}
        static = {a: np.array(v) for a, v in second[k]['coefficients'].items()}
        prices = {tag: second[k]['rates'][tag]['full']['price'] for tag in ('fresh', 'full')}
        studies = {}
        for group, name in [(earlier, 'earlier'), (later, 'later')]:
            base = evaluate(group, x, counts, initial, k, original)[0]
            inputs = prepared(group, z, uniform, k)
            simple = predict(inputs, static, np.ones(group.n, bool))
            simple['cut'] = crossed(inputs, static['full'])['cut']
            if name == 'later':
                checked(np.allclose(simple['full'].mean(0), second[k]['brier']['full'],
                                    rtol=0., atol=1e-12), 'late full curve')
            studies[name] = {key: diagnostics(loss, prices)
                             for key, loss in [('temporal', base), ('static', simple)]}
        out[k] = dict(prices=prices)
        for arm in ('temporal', 'static'):
            a = studies['earlier'][arm]
            b = studies['later'][arm]
            out[k][arm] = {key: dict(early=interval(a[key], weights), late=interval(b[key], weights),
                                    change=interval(b[key]-a[key], weights)) for key in a}
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    print(out)


if __name__ == '__main__':
    main()
