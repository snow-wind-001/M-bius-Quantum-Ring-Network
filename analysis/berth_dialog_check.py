"""Hash and recompute offline E37 aggregate invariants. No external corpus or model needed."""
from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path

from experiments.berth_dialog import OUT, LOCK, FINGERPRINT, inputs
from mqr.studies.berth_dialog import MODES


def check(r: dict) -> None:
    if r['inputs'] != inputs() or inputs()['analysis/berth_dialog_plan.md'] != LOCK:
        raise ValueError('Input file mismatch')
    if r['data'] != FINGERPRINT:
        raise ValueError('Corpus fingerprint mismatch')
    src = r['source']
    if (src['new_dialogues'],src['earlier'],src['sentences'],src['sentence_overlap'],
        src['prior_id_overlap']) != (500,2804,1000,0,0):
        raise ValueError('Data coverage mismatch')
    if sum(src['fields'].values())!=500 or any(k.endswith(('.accept','.reject')) for k in src['fields']):
        raise ValueError('Target mismatch')
    if r['direct_max'] > 1.e-10 or not r['direct_match']:
        raise ValueError('Direct implementation differs')
    metrics = r['metrics']
    for name in MODES:
        row = metrics[name]
        if (not math.isclose(sum(row['fee_by_course'])*10,row['paid']) or
                row['paid'] > 200 or row['moved'] > row['paid'] or row['min_slack'] < -1.e-10):
            raise ValueError((name,'fees or protection'))
        if not math.isclose(sum(row['end_by_course'])*60,row['hits'][0]) or row['hits'][1]!=300:
            raise ValueError((name,'score counts'))
        t = row['n80']
        if t['start'] + t['gained'] - t['lost'] != t['final']:
            raise ValueError((name,'transition accounting'))
        if (t['stable'][-1],t['first'][-1]) != (t['final'],t['ever']):
            raise ValueError((name,'acquisition totals'))
        for i, key in enumerate(('first','stable')):
            curve = t[key]
            if sorted(curve) != curve or not math.isclose(t['mean'][i],5-sum(curve)/50):
                raise ValueError((name,'failure penalty'))
        expected = sum(row['fee_by_course'][-2:])/2 - sum(row['fee_by_course'][:2])/2
        if not math.isclose(row['fee_last_vs_first'][0],expected,abs_tol=1.e-10):
            raise ValueError((name,'time contrast'))
    for mode in ('weights_same','same','direct'):
        if metrics[mode]['paid'] != metrics['main']['paid']:
            raise ValueError('Payment mismatch')
    if metrics['reset_full']['paid'] != 200 or metrics['full']['paid'] != 200:
        raise ValueError('Not fully observed')
    v, contrasts = metrics['main'],r['contrasts']
    gate = dict(falling=v['fee_last_vs_first'][2]<0, cheaper=contrasts['reset']['cost'][2]<0,
                level=v['late'][0]>=80., reset=contrasts['reset']['late'][1]>=-5.,
                full=contrasts['full']['late'][1]>=-5., base=r['static']['average']['gap'][1]>=-5.,
                retention=v['old'][2]<=5.)
    if gate != r['gates']:
        raise ValueError('Predeclared endpoint mismatch')


def check_extension(r: dict, supplement: dict) -> None:
    """Verify post hoc totals without relying on a float comparison at a closed endpoint."""
    source = Path(__file__).with_name('berth_dialog_exact.py')
    if (sha256(source.read_bytes()).hexdigest() != supplement['code_sha256']
            or sha256(OUT.read_bytes()).hexdigest() != supplement['input_sha256']):
        raise ValueError('Supplement fingerprint')
    for mode in ('main', 'unprotected'):
        row = supplement[mode]
        loss = row['exact']
        if loss['denominator'] != 180 or loss['resamples'] != 10**10:
            raise ValueError('Old examination or bootstrap size')
        for a,b in zip(loss['numerators'], loss['pp'], strict=True):
            if not math.isclose(a*100 / loss['denominator'],b,abs_tol=1.e-12):
                raise ValueError('Wrong percentage')
        if [loss['numerators'][0],*row['sampled']] != loss['numerators']:
            raise ValueError('Empirical and sampled intervals disagree')
        for percentage, observed in zip(loss['pp'],r['metrics'][mode]['old'],strict=True):
            if not math.isclose(percentage,observed,abs_tol=1.e-12):
                raise ValueError('Integer check disagrees with recorded percentages')
        threshold = 20*loss['numerators'][-1] <= loss['denominator']
        if threshold != row['exact_pass'] or threshold != row['sampled_pass']:
            raise ValueError('Integer boundary')
    main = r['metrics']['main']
    domains = list(supplement['domain'].values())
    totals = [sum(d[k] for d in domains) for k in ('n','before','after','lexical','paid')]
    if totals != [300,round(sum(main['zero_by_course'])*60),main['hits'][0],
                  r['static']['user_words']['correct'],main['paid']]:
        raise ValueError('Per-domain totals')
    if supplement['cue_equal']['paid'] != main['paid']:
        raise ValueError('Cue-only payment count')
    for name in ('cue_active','cue_equal','cue_full'):
        cue = supplement[name]
        if not math.isclose(cue['overall_gap'][0],(main['hits'][0]-cue['hits'])/3):
            raise ValueError('Control difference')


if __name__ == '__main__':
    report = json.loads(OUT.read_bytes())
    extension = json.loads(OUT.with_name('berth_dialog_exact.json').read_bytes())
    check(report)
    check_extension(report,extension)
    print('E37 dialog summary verified, raw retention flag',report['gates']['retention'],
          'integer retention flag',extension['main']['exact_pass'])
