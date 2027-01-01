"""Same marginal contamination with different prior dependence."""
from concurrent.futures import ProcessPoolExecutor
import json

from experiments.estuary_study import DATA, ROOT, KEYS, TEXT, digest, sequence, setup, summary
from mqr.studies.estuary_agent import Diagnostic, Coupled

PLAN = ROOT/'analysis/estuary_grain_plan.md'
OUT = DATA/'estuary_grain.json'
SEEDS = range(21301,21333)


def run(seed: int) -> tuple:
    args = setup(seed)
    runs = {a:sequence(seed,a,*args,factory=Coupled) for a in ('joint','cold')}
    runs['row'] = sequence(seed,'joint',*args,factory=Diagnostic)
    runs['cold_row'] = sequence(seed,'cold',*args,factory=Diagnostic)
    print(seed,flush=True)
    return seed,runs


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = dict(pool.map(run,SEEDS))
    report = dict(plan=digest(PLAN),keys=digest(KEYS),text=digest(TEXT),rows=rows,summary=summary(rows))
    OUT.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
