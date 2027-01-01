"""E36. Verify the public aggregate accounting without downloading WOZ or running Qwen."""
from __future__ import annotations

from hashlib import sha256
import json

from experiments.cove_dialog import OUT, PLAN, LOCK, FINGERPRINT, require


def check(report: dict) -> None:
    """Check protected vs unprotected, timing-free totals, split and decision gates."""
    require(sha256(PLAN.read_bytes()).hexdigest()==LOCK==report['plan'],'plan')
    require(report['data']==FINGERPRINT, 'data hash')
    source = report['source']
    require(source['distinct']==source['pair_count']==700 and source['previous']==2104,'counts')
    require(sum(source['matched_fields'].values())==350,'pairing')
    require(source['overlap']==source['exchange_overlap']==0,'old-data overlap')
    main = report['metrics']['main']
    for name,stats in report['metrics'].items():
        require(stats['students']==10 and len(stats['final'])==len(stats['paid'])==5, 'people')
        require(all(0<=p<=6 for p in stats['paid']), 'payments')
        require(sum(stats['exam_correct'])==stats['exam_total']==round(80*sum(stats['final'])),
                'exam accounting')
        require(round(10*sum(stats['paid']))==stats['paid_total']<=300, 'total')
        require(stats['accepted']<=stats['paid_total'] and stats['min_slack']>=-1e-10, 'anchors')
        require(abs(stats['late'][0]-50*sum(stats['final'][-2:]))<1e-8,'late aggregate')
        require(abs(stats['spend'][0]-.5*sum(stats['paid'][-2:]))<1e-8,'late payments')
        require(all(abs(a-b)<1e-8 for a,b in (
            (report['contrasts'][name]['saved'][0],stats['spend'][0]-main['spend'][0]),
            (report['contrasts'][name]['accuracy'][0],main['late'][0]-stats['late'][0]))),
            'paired means')
        p = stats['n80']
        require(p['end']==p['initial']+p['new']-p['lost'],'threshold accounting')
        require(p['ever']==p['first'][-1] and p['end']==p['sustained'][-1],'threshold status')
        for seq,mean in zip([p['first'],p['sustained']],p['mean']):
            require(len(seq)==7 and sorted(seq)==seq,'cumulative count')
            require(abs(mean-(7-sum(seq)/50))<1e-8,'cost including failures')
    require(report['direct_match'] and report['direct_error']<1e-10,'Givens')
    require(report['metrics']['full']['paid_total']==report['metrics']['reset_full']['paid_total']==300,
            'full payment')
    require(main['paid']==report['metrics']['same_receipts']['paid'],'same receipts')
    c = report['contrasts']
    gates = dict(spend_falls=main['savings'][1]>0,cheaper=c['reset']['saved'][1]>0,
                 reset=c['reset']['accuracy'][1]>=-5,full=c['full']['accuracy'][1]>=-5,
                 initial=report['static']['average']['delta'][1]>=-5,
                 old=main['old_points'][2]<=5)
    require(gates==report['gates'],'joint decision')


if __name__=='__main__':
    check(json.loads(OUT.read_text()))
    print('E36 dialog aggregate checks passed')
