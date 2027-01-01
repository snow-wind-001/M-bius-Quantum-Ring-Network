"""Read-only paired local report. Never serves results or prints lesson contents."""

from __future__ import annotations

import argparse
import json
from experiments.pier_live import Journal, effective, session_path


def quotient(x: int, n: int) -> float | None:
    return x/n if n else None


def summarize(rows: list, tests: int) -> dict:
    """Descriptors only. Keep skips, unanswered offers and zero-feedback courses visible."""
    total = len(rows)
    def add(k):
        return sum(r[k] for r in rows)
    result = dict(courses=total,finished=add('finished'),zero_paid=total-sum(r['paid']>0 for r in rows))
    for k in ('actions','unasked','asked','paid','skipped','changed','paid_changed',
              'train_waiting','train_corrected','exam_offered','exam_scored','exam_skipped',
              'exam_waiting','exam_corrected','experienced_hits','cold_hits','controller_hits',
              'experienced_only','cold_only'):
        result[k] = add(k)
    result['teacher_labels'] = result['paid']+result['exam_scored']
    result['response_clicks'] = (result['teacher_labels']+result['train_corrected']+
                                 result['exam_corrected']+result['skipped']+result['exam_skipped'])
    for group in ('train','exam'):
        for field in ('process','correction','wall','observed'):
            key = group+'_'+field
            values = [r[key] for r in rows if r[key] is not None]
            result[key+'_ms'] = round(sum(values)/1.e6,3) if values else None
            if field in ('wall','observed'):
                result[key+'_measured_courses'] = len(values)
        for kind in ('answer','skip'):
            key = group+'_human_'+kind
            count = add(key+'_count')
            elapsed = add(key)/1.e6
            result[key+'_ms'] = round(elapsed,3) if count else None
            result[key+'_mean_ms'] = round(elapsed/count,3) if count else None
            result[key+'_count'] = count
        result[group+'_unmeasured_waits'] = add(group+'_unmeasured_waits')
    for k in ('prepare_ns','encode_ns','policy_ns','shadow_ns','white_ns','controller_settle','shadow_settle'):
        result[k.removesuffix('_ns')+'_ms'] = round(add(k)/1.e6,3)
    planned = total*tests
    answered = add('exam_scored')
    result['exam_planned'] = planned
    result['exam_missing'] = planned-answered
    for name in ('controller','experienced','cold'):
        good = add(name+'_hits')
        result[name+'_answered_accuracy'] = quotient(good,answered)
        result[name+'_planned_bounds'] = [quotient(good,planned),
                                          quotient(good+planned-answered,planned)]
    gap = add('experienced_only')-add('cold_only')
    result['paired_gap_answered'] = quotient(gap,answered)
    result['paired_gap_planned_bounds'] = [quotient(gap-(planned-answered),planned),
                                           quotient(gap+(planned-answered),planned)]
    result['paid_per_assignment'] = quotient(add('paid'),total)
    result['offers_per_assignment'] = quotient(add('asked'),total)
    result['skip_fraction'] = quotient(add('skipped'),add('asked'))
    result['exam_coverage'] = quotient(answered,planned)
    result['controller_time_per_assignment_ms'] = quotient(
        result['policy_ms']+result['controller_settle_ms'],total)
    return result


def randomized_gap(left: dict, right: dict) -> dict:
    """Difference in descriptive assignment-arm means. No assumption of iid lessons."""
    keys = ('paid_per_assignment','offers_per_assignment','controller_time_per_assignment_ms',
            'controller_answered_accuracy','exam_coverage','skip_fraction')
    gap = {key:(left[key]-right[key] if None not in (left[key],right[key]) else None)
           for key in keys}
    a,b = left['controller_planned_bounds'],right['controller_planned_bounds']
    gap['controller_planned_bounds'] = ([a[0]-b[1],a[1]-b[0]]
                                        if None not in a+b else [None,None])
    return gap


def details(records: list) -> dict:
    """Correct the effective label, never the fee, elapsed exposure, or controller identity."""
    events = effective(records)
    assert events[0]['op']=='begin'
    arm = events[0]['arm']
    row = dict(number=events[0]['course'],arm=arm,finished=int(events[-1]['op']=='finish'))
    for group,name in (('training','train'),('evaluation','exam')):
        part = [e for e in records if e['stream']==group]
        start = part[0]['started_ns'] if part else None
        closed = bool(part and part[-1]['op']==('seal' if name=='train' else 'finish'))
        elapsed = part[-1]['ready_ns']-start if part else -1
        row[name+'_observed'] = elapsed if elapsed>=0 else None
        row[name+'_wall'] = row[name+'_observed'] if closed else None
        row[name+'_process'] = sum(e['process_ns'] for e in part if e['op']!='correct')
        row[name+'_correction'] = sum(e['process_ns'] for e in part if e['op']=='correct')
        row[name+'_corrected'] = sum(e['op']=='correct' for e in part)
        row[name+'_unmeasured_waits'] = sum(e.get('wait_ns',0) is None for e in part)
        for kind,op in (('answer','mark'),('skip','skip')):
            times = [e['wait_ns'] for e in part if e['op']==op and e['wait_ns'] is not None]
            row[name+'_human_'+kind] = sum(times)
            row[name+'_human_'+kind+'_count'] = len(times)
    train = [e for e in events if e['stream']=='training']
    offers = [e for e in train if e['op']=='ask']
    marked = [e for e in train if e['op']=='mark']
    row['actions'] = len(offers)
    row['prepare_ns'] = events[0]['prepare_ns']
    row['encode_ns'] = events[0]['encode_ns']
    row['asked'] = sum(e['train']['asked'] for e in offers)
    row['unasked'] = len(offers)-row['asked']
    row['changed'] = sum(e['train']['changed'] for e in offers)
    row['paid'] = len(marked)
    row['skipped'] = sum(e['op']=='skip' for e in train)
    row['train_waiting'] = row['asked']-row['paid']-row['skipped']
    row['paid_changed'] = sum(a['train']['changed'] for a,b in zip(train,train[1:]) if b['op']=='mark')
    for f in ('policy_ns','shadow_ns','white_ns'):
        row[f] = sum(e[f] for e in offers)
    for idx,k in ((arm,'controller_settle'),(1-arm,'shadow_settle')):
        row[k] = sum(e['settle_ns'][idx] for e in marked)
    tests = [e for e in events if e['stream']=='evaluation']
    row['exam_offered'] = sum(e['op']=='test' for e in tests)
    row['exam_skipped'] = sum(e['op']=='skip' for e in tests)
    matches = [[int(int(b['correct'])==v) for v in a['exam']['predictions']]
               for a,b in zip(tests,tests[1:]) if b['op']=='mark']
    row['exam_scored'] = len(matches)
    row['exam_waiting'] = row['exam_offered']-row['exam_skipped']-len(matches)
    row['experienced_only'] = matches.count([1,0])
    row['cold_only'] = matches.count([0,1])
    for j,k in ((0,'experienced'),(1,'cold'),(arm,'controller')):
        row[k+'_hits'] = sum(v[j] for v in matches)
    assert row['train_waiting'] in (0,1) and row['exam_waiting'] in (0,1)
    return row


def report(j: Journal) -> dict:
    records = j.records
    rows = [details([e for e in records if e['course']==n]) for n in range(1,j.tutor.counter+1)]
    result = dict(policy=j.policy,tests_per_course=j.tests,
                  all=summarize(rows,j.tests),arms={},courses=[])
    for arm,label in enumerate(('experienced','cold')):
        group = [r for r in rows if r['arm']==arm]
        result['arms'][label] = dict(assigned=summarize(group,j.tests),
                                     finished=summarize([r for r in group if r['finished']],j.tests))
    result['experienced_minus_cold'] = {
        key:randomized_gap(result['arms']['experienced'][key],result['arms']['cold'][key])
        for key in ('assigned','finished')}
    for row in rows:
        result['courses'].append(dict(number=row['number'],controller=('experienced','cold')[row['arm']],
                                      metrics=summarize([row],j.tests)))
    assert all(s.paid==result['all']['paid'] for s in j.tutor.pair)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    args = parser.parse_args()
    archive = Journal.offline(session_path(args.name))
    print(json.dumps(report(archive),indent=2,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main()
