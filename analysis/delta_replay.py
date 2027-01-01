"""Audit the four E20 paid streams and rerun the first four learners in each."""
from concurrent.futures import ProcessPoolExecutor
import json

from experiments import delta_stream, delta_study, delta_teach, delta_trust

MODS = (delta_study,delta_teach,delta_stream,delta_trust)
OUT = delta_study.DATA/'delta_replay.json'


def verify(ok: bool) -> None:
    if not ok:
        raise ArithmeticError('Replay or accounting mismatch')


def untimed(x):
    if isinstance(x,dict):
        return {k:untimed(v) for k,v in x.items() if k!='ms'}
    if isinstance(x,(tuple,list)):
        return [untimed(v) for v in x]
    return x


def roll(name: str, row: dict) -> tuple:
    games,charges = 0,0
    if name=='delta_study':
        old = sum(x['paid'] for x in row['initial'])
        games += 16
        charges += old
        for scenario in ('fixed','auto'):
            for arm,stud in row[scenario].items():
                lessons = stud['lessons']
                verify(len(lessons)==12 and all(len(v['score'])==4 for v in lessons))
                verify(sum(v['paid'] for v in lessons)==stud['paid'])
                verify(stud['prior']==(0 if arm=='cold' else old))
                verify(stud['total']==stud['prior']+stud['paid'])
                for v in lessons:
                    verify(v['writes']==1+v['paid'] and v['exam'][-1][0]==v['paid'])
                games += len(lessons)*4
                charges += stud['paid']
    elif name=='delta_teach':
        old = row['guard_active']['total']-192
        games,charges = 16,old
        for item in row.values():
            verify(item['total']==old+192 and len(item['lessons'])==12)
            verify(all(len(v['exam'])==17 for v in item['lessons']))
            games += 12
            charges += 192
    else:
        for env in row.values():
            for a,x in env.items():
                lessons = x['lessons']
                verify(len(lessons)==(16 if a.startswith('cold') else 20))
                verify(all(len(v['margins'])==2 and len(v['exam'])==1+v['paid'] for v in lessons))
                verify(sum(v['paid'] for v in lessons)==x['total'])
                verify(sum(v['paid'] for v in lessons[-16:])==x['paid'])
                games += 2*len(lessons)
                charges += x['total']
    return games,charges


def main() -> None:
    result = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for m in MODS:
            label = m.__name__.split('.')[-1]
            records = json.loads(m.OUT.read_text())
            verify(records['plan']==m.digest(m.PLAN))
            verify(records['inputs']==[m.digest(m.TEXT),m.digest(m.KEYS)])
            verify(list(map(int,records['rows']))==list(m.SEEDS))
            stats = [roll(label,record) for record in records['rows'].values()]
            seeds = list(m.SEEDS[:4])
            for seed,row in pool.map(m.run,seeds):
                verify(untimed(row)==untimed(records['rows'][str(seed)]))
            result[label] = dict(archive=m.digest(m.OUT),checked=len(stats),reran=seeds,
                                 games=sum(g for g,_ in stats),paid=sum(n for _,n in stats))
            print(label,result[label],flush=True)
    OUT.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
