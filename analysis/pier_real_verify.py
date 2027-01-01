"""Offline integrity and cost audit of E35 saved counters, independent of the model."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent


def verify() -> dict:
    """Derive rates, flips, paired thresholds and guard checks from per-stream counts."""
    result = json.loads((DIR/'results/pier_real.json').read_text())
    assert result['plan'] == sha256((DIR/'pier_real_plan.md').read_bytes()).hexdigest()
    earlier = json.loads((DIR/'results/harbor_real.json').read_text())
    assert result['model'] == earlier['encoder']['checkpoint']
    assert result['data'] == earlier['sha256']
    source = result['source']
    assert source['earlier'] == 1776 and source['fresh'] == 264
    assert source['earlier_id_overlap'] == source['earlier_pair_overlap'] == 0
    assert source['matched_reuse'] == 144
    groups = result['groups']
    assert len(groups) == 6
    draws = np.random.default_rng(3503).integers(12,size=(10000,12))
    summary = {}
    for stage, n in (('fresh',6),('matched',12),('shuffled',6)):
        tab = result['summary'][stage]
        count = {k:np.concatenate([q['right'][stage][k] for q in groups]) for k in tab['totals']}
        for k, v in count.items():
            assert v.shape == (12,5) and np.all((0 <= v) & (v <= n))
            assert v.sum(0).tolist() == tab['totals'][k]
            diff = np.concatenate([q['flips'][stage][k] for q in groups])
            ref = count['live_transfer']
            assert diff.sum(0).tolist() == tab['flips'][k]
            assert (np.abs(v-ref) <= diff).all() and (diff <= np.minimum(v+ref, 2*n-v-ref)).all()
            assert ((v-ref+diff)%2 == 0).all()
            score = v*5 >= 4*n
            cumulative = score.cumsum(1)>0
            assert cumulative.sum(0).tolist() == tab['threshold'][k]['ever']
            assert score.sum(0).tolist() == tab['threshold'][k]['current']
        for k, v in tab['contrasts'].items():
            if k.startswith('full_'):
                other = count[dict(full_live='live_transfer', full_cold='live_cold',
                                   full_linear='linear_cold')[k]][:,4]
            else:
                other = count[k][:,2]
            d = count['live_transfer'][:,2]-other
            bounds = np.percentile(d[draws].sum(1)*100/(n*12), [2.5,97.5])
            np.testing.assert_allclose(v, [100*d.sum()/(n*12), *bounds], atol=1.e-10)
        summary[stage] = dict(gate=tab['test_gate'], counts=tab['totals'],
                              contrasts=tab['contrasts'], flips=tab['flips'])
    for group in groups:
        assert group['encoding']['rel'] < 1.e-4
        assert min(group['audit']['path']['live']) > 0
        assert group['audit']['path']['cut'][0] == 0 and group['audit']['path']['cut'][1] > 0
        for name, rec in group['retained'].items():
            if 'sealed' in name:
                assert rec['flips'] == [0,0] and rec['max_delta'] == 0
        for name, rec in group['audit']['updates'].items():
            if name.startswith('cut_'):
                assert np.max(rec['feedback_grad']) == 0.
            assert np.all(np.isfinite(rec['grad']))
    for suffix in ('shift','recode'):
        path = DIR/'results'/f'pier_real_{suffix}.json'
        r = json.loads(path.read_text())
        assert r['plan'] == sha256((DIR/f'pier_real_{suffix}_plan.md').read_bytes()).hexdigest()
        assert r['model'] == result['model']
        if suffix == 'recode':
            assert r['used_split'] == earlier['coverage']['split']
            for name, entry in r['arms'].items():
                assert entry['canonical'] == result['summary']['matched']['totals'][name][0]
                assert entry['canonical'] == entry['with_cue'] + entry['without_cue']
                for vote in ('weighted','majority'):
                    c = np.asarray(entry[vote])
                    assert c.shape == (9,12) and np.all(c[0]==6)
                    assert np.all((c>=0)&(c<=12))
        else:
            assert r['source']['source_split'] == result['source']['split']
            n = r['source']['students']
            assert r['source']['new_dialogues'] == 8*n
            assert sum(r['source']['fields'].values()) == 4*n
            scores = {k:np.vstack([g['right'][k] for g in r['groups']]) for k in r['counts']}
            draws = np.random.default_rng(3512).integers(n,size=(10000,n))
            for key, rows in scores.items():
                assert rows.shape == (n,5) and rows.sum(0).tolist() == r['counts'][key]
                assert np.all((rows>=0)&(rows<=4))
            for key, contrast in r['contrasts'].items():
                alt = scores[key.replace('full_','live_')][:,4 if key.startswith('full_') else 2]
                gap = scores['live_transfer'][:,2]-alt
                bounds = np.percentile(gap[draws].sum(1)*100/(4*n),[2.5,97.5])
                np.testing.assert_allclose(contrast,[gap.sum()*100/(4*n),*bounds],atol=1.e-10)
    return summary


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
