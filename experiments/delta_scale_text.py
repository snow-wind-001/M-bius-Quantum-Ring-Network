"""Add 108 regular and 16 null-task name keys to 20 E19 keys with local Qwen3-0.6B."""
from __future__ import annotations

import json

from experiments.shore_study import DATA, ROOT, TEXT, digest
from experiments.shore_text import Language

PLAN = ROOT/'analysis/delta_scale_plan.md'
KEYS = DATA/'shore_names.json'
OUT = DATA/'delta_scale_text.json'


def names() -> list[str]:
    a = 'azure stone jade lunar violet scarlet navy solar ochre forest misty silver'.split()
    b = 'stream ridge tide lake breeze valley glade sunrise thunder'.split()
    return [f'{x} {y}' for x in a for y in b]


def main() -> None:
    items = names()+[f'quiet {v}' for v in
                     'acorn berry grain tree dome hill bay ocean ice oasis spark snow wind rain oak dune'.split()]
    keys = json.loads(TEXT.read_text())['keys']
    keys.update(json.loads(KEYS.read_text())['keys'])
    source = len(keys)
    engine = Language('cpu')
    for i in range(0,len(items),6):
        batch = items[i:i+6]
        keys.update(zip(batch,engine.keys(batch)))
        print(len(keys),flush=True)
    if source!=20 or len(keys)!=144:
        raise AssertionError('Duplicate language keys')
    OUT.write_text(json.dumps(dict(original=source,plan=digest(PLAN),text=digest(TEXT),extra=digest(KEYS),
                                   keys=keys),allow_nan=False,indent=1)+'\n')


if __name__=='__main__':
    main()
