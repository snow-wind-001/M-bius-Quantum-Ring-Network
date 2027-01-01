"""Verify retrospective counts, adaptation chronology and conditional risk diagnostics."""
from __future__ import annotations

import json

from analysis.dune_all_check import paired
from analysis.reef_cost_check import report
from experiments import reef_cost_compact as study

OUT = study.FILE.with_name(study.FILE.stem+'_check.json')


def trace(arm: str, row: dict) -> dict:
    """Audit-only true-course mistakes. The actor only uses its certified counts."""
    fixed = {'frozen': 0, 'patient': -3, 'urgent': 4}
    debt = peak = bad = loss = spent = changes = certified = observed = 0
    active = 0
    for item in row['ledger']:
        wrong = 32-item['hits']
        # The E28 audit marks concentration before the direct-lookup override.
        # A replay determined without payment has no multi-step proposal.
        established = item['repeat'] and item['left'] == 1 and not item['paid']
        if established:
            assert wrong == 0
        used = item['active'] and not established
        if 'controller' in item:
            before, price, k, mistakes, after = item['controller']
            assert before == debt and price == fixed.get(arm, before)
            assert (k >= 0) == bool(used and item['known_lag'])
            if k >= 0:
                assert k == item['proposed']
                changes += price != 0
            if k >= 0 and item['paid'] and item['left'] == 1:
                assert mistakes == wrong
                observed += 32 - item['paid']
                certified += 1
                if item['code'] % 8 != k:
                    debt = max(-6, min(6, debt+2*wrong-5))
            else:
                assert mistakes is None
            assert after == debt
        if used:
            active += 1
            spent += item['paid']
            if item['proposed'] != item['code'] % 8:
                bad += 1
                loss += wrong
                peak = max(peak, loss-2.5*bad)
    return dict(active=active, wrong_prior=bad, errors=loss, peak=peak,
                active_fee=spent, certified=certified, recovered=observed, shifts=changes)


def main() -> None:
    result = report(study)
    rows = json.loads(study.FILE.read_bytes())['rows']
    diagnostics = {a: [trace(a, row[a]) for row in rows.values()] for a in study.ARMS}
    for arm, rr in diagnostics.items():
        result['stats'][arm].update({'risk_'+k: v for k, v in paired(rr).items()})
        if arm == 'compact':
            continue
        delta = [{'risk_'+k: x[k]-y[k] for k in x}
                 for x, y in zip(diagnostics['compact'], rr, strict=True)]
        test = result['diff'][arm]
        test['delta'].update(paired(delta))
        test['bounded_premium'] = bool(test['delta']['risk_peak'][2] < 0
                                       and test['delta']['total'][2] <= 3
                                       and all(v for k, v in test['gates'].items() if k != 'price'))
    OUT.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    print(result['games'], result['drift'])
    for arm, stat in result['stats'].items():
        score = result['diff'].get(arm, {})
        print(arm, ' '.join(f'{stat[k][0]:.4f}' for k in
                            ('total', 'new_actions', 'exceptions_actions', 'first_ex',
                             'new_first', 'new_unique', 'new_miss', 'risk_peak')),
              score.get('passed'), score.get('bounded_premium'), score.get('delta', {}).get('total'))


if __name__ == '__main__':
    main()
