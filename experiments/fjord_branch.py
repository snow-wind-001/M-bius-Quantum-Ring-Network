"""Fresh paired diagnostic tasks for the E22 learner. No lesson identifiers beyond aliases."""
from concurrent.futures import ProcessPoolExecutor
import json

from experiments.estuary_study import DATA, ROOT, KEYS, TEXT, digest, sequence, setup, summary
from mqr.studies.fjord_sources import Diagnostic, Sources, Combined

PLAN = ROOT/'analysis/fjord_branch_plan.md'
OUT = DATA/'fjord_branch.json'
ARMS = {'prior':Diagnostic,'basis':Sources,'both':Combined}
SEEDS = range(22101,22125)


def run(seed: int) -> tuple:
    args = setup(seed)
    rows = {name:sequence(seed,'joint',*args,factory=arm) for name,arm in ARMS.items()}
    print(seed,flush=True)
    return seed,rows


def main() -> None:
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = dict(pool.map(run,SEEDS))
    data = dict(plan=digest(PLAN),keys=digest(KEYS),text=digest(TEXT),summary=summary(rows),rows=rows)
    OUT.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
