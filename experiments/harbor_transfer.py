"""Re-evaluate the pre-specified unfamiliar probes with a fixed orthogonal turn for new keys."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json

from analysis.harbor_summary import matched, reduce, summarize
from experiments import harbor_online as m
from experiments.harbor_rank import compare, compact
from mqr.studies.harbor_turn import Adaptive


def study(seed: int) -> dict:
    parent, ctx, frame, info = m.setup(seed)
    frozen = json.loads((m.DATA/f'harbor_{seed}.json').read_bytes())
    if frozen['parent'] != info['parent'] or frozen['layouts'] != info['layouts']:
        raise ArithmeticError('Unpaired source')
    s = Adaptive(parent, 'early', 'turned')
    outcomes = {}
    lens = info['lens']
    tests = {0:(64,'major_pre'), 8:(64,'major_post'), sum(lens[:4]):(72,'exact_pre'),
             sum(lens[:5]):(72,'exact_post')}
    for t in range(max(tests)+1):
        if t in tests:
            offset, prefix = tests[t]
            for tag, use in [('full',[True,True]), ('no_place',[False,True]),
                             ('no_law',[True,False]), ('reset',[False,False])]:
                name = prefix+'_'+tag
                if name not in frozen['probes']:
                    continue
                outcomes[name] = []
                for j,original in enumerate(frozen['probes'][name]):
                    student = s.fork()
                    student.context.use = use
                    row = m.run(student,offset+j,ctx)
                    compare(row,original,False)
                    m.verify(student)
                    outcomes[name].append({k:v for k,v in compact(row).items()
                                            if k not in ('failed','chart')})
        if t < max(tests):
            compare(m.run(s,t,ctx),frozen['streams']['early']['rows'][t],False)
    print(seed, sum(r['qualified'] for v in outcomes.values() for r in v),flush=True)
    return dict(seed=seed,probes=outcomes)


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        students = list(pool.map(study,m.SEEDS))
    groups = {k:[s['probes'][k] for s in students] for k in students[0]['probes']}
    report = {k:summarize(g) for k,g in groups.items()}
    diffs = {}
    for name in ('major','exact'):
        for ref in ('pre_full','post_no_law','post_no_place','post_reset'):
            diffs[name+'-'+ref] = matched([reduce(r) for r in groups[name+'_post_full']],
                                         [reduce(r) for r in groups[name+'_'+ref]])
    (m.ROOT/'analysis/results/harbor_transfer.json').write_text(
        json.dumps(dict(students=students,report=report,diffs=diffs),allow_nan=False,separators=(',',':')))
