"""E42F. Regrade frozen lesson updates with different public board estimates."""
from pathlib import Path

import numpy as np

from analysis import crossing42_stream as stream
from mqr.studies.crossing42_student import Student

run = stream.run
OUT = run.env.DATA/'crossing42_scale_transfer.json'
SCALED = run.env.DATA/'crossing42_scaled.npz'


def replay(log: dict, syllabus: list, policy: str) -> stream.Trace:
    """Use the original three signed contrasts, never an answer from a new front end."""
    trace = stream.Trace()
    student = Student(policy)
    for idx,(_,(_,key,_)) in enumerate(syllabus):
        student.begin(key)
        trace.observe('begin',student)
        for game in log['games']:
            if game['idx']!=idx or game['review']:
                continue
            for event in game['events']:
                if event['buy']:
                    i,j = event['ij']
                    x = np.asarray(event['x'])
                    student.update(x[j]-x[i],event['bit'])
                    trace.observe('paid',student)
        assert len(student.cards)==log['lessons'][idx]['paid']
        student.seal()
        trace.observe('end',student)
    return trace


def main() -> None:
    keys = run.sources()
    words = run.env.lang.load()
    _,_,labels,points,seen = stream.exam()
    tasks = [run.tasks(seed) for seed in run.SEEDS]
    traces = []
    for seed,syllabus in zip(run.SEEDS,tasks,strict=True):
        logs = run.base.run.load(seed,keys,run.DIR)
        traces.append({name:replay(logs[source],syllabus,policy)
                       for name,source,policy in [('bank','bank','bank'),('solo','solo','solo'),
                                                  ('same','bank','solo')]})
    out,arrays = {},{}
    for mode in ('rank','shape','repeat','more'):
        source = stream.SOURCE if mode in ('rank','shape') else SCALED
        with np.load(source,allow_pickle=False) as archive:
            fields = stream.old.space.fields(archive[f'online_{mode}_scores'],points)
        cases = fields,None,labels,points,seen
        rows = [{m:stream.grade(path,t,cases,m,words) for m,path in paths.items()}
                for t,paths in zip(tasks,traces,strict=True)]
        data = {m:{k:np.stack([r[m][k] for r in rows]) for k in rows[0][m]} for m in rows[0]}
        with np.load(stream.OUT.with_suffix('.npz'),allow_pickle=False) as original:
            for m,row in data.items():
                for k,arr in row.items():
                    if mode=='rank' or k=='paid':
                        np.testing.assert_array_equal(arr,original[f'{m}_{k}'])
                    np.testing.assert_array_equal(row['hits'][:,:,0],original[f'{m}_hits'][:,:,0])
                arrays[f'{mode}_{m}'] = row
        summary = stream.old.summarize(data)
        summary['diagnostic'] = stream.breakdown(data,tasks,words)
        out[mode] = summary
        print(mode,summary['diagnostic']['bank']['all'],flush=True)
    out['sources'] = {p.name:run.fit.old.digest(p) for p in (
        stream.SOURCE,SCALED,stream.OUT,stream.OUT.with_suffix('.npz'),
        Path(stream.__file__),Path(__file__),Path(__file__).with_name('crossing42_scale_transfer_plan.md'))}
    stream.old.inlet40_score.save(OUT,out,arrays)


if __name__=='__main__':
    main()
