"""Independent comparison of prequential admission-aware question selection."""
from concurrent.futures import ProcessPoolExecutor
import json

from experiments.estuary_study import DATA, ROOT, KEYS, TEXT, digest, sequence, setup, summary
from mqr.studies.estuary_agent import Diagnostic

PLAN = ROOT/'analysis/estuary_price_plan.md'
OUT = DATA/'estuary_price.json'
SEEDS = range(21101,21133)


def run(seed: int) -> tuple:
    args = setup(seed)
    runs = {a:sequence(seed,a,*args,factory=Diagnostic) for a in ('joint','local','cold')}
    runs['entropy'] = sequence(seed,'joint',*args)
    print(seed,flush=True)
    return seed,runs


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = dict(pool.map(run,SEEDS))
    report = dict(plan=digest(PLAN),keys=digest(KEYS),text=digest(TEXT),rows=rows,summary=summary(rows))
    OUT.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
