"""E26B sensitivity to unbalanced time assignments at exactly the same label count."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch

from experiments import sounder_loop_adapt as mod
from experiments.sounder_loop_train import compare
from mqr.studies.sounder_loop import Episodes, simulator
from mqr.studies.sounder_loop_fresh import WORDS

OUT = mod.OUT.with_name('sounder_loop_teaching.json')
PLAN = OUT.parents[1] / 'sounder_loop_teaching_plan.md'


def general(x: torch.Tensor, rows: Episodes) -> torch.Tensor:
    """Full dual solution, including arbitrary order imbalances."""
    u, v = x[:, rows.message[:, :, 0]]
    sign = (rows.proposal[:, :, 0] - rows.start).sign()
    design = torch.cat((u, sign[..., None] * v), -1)
    y = 2 * (rows.target == rows.proposal[:, :, 0]).double() - 1
    g = design @ design.mT
    dual = torch.linalg.solve(g + 2 * mod.REG * torch.eye(g.shape[-1], dtype=x.dtype), y[..., None])
    return (design.mT @ dual).reshape(len(y), 2, -1)


def reschedule(first: Episodes) -> Episodes:
    # Simulate the answer for the chosen orientation only. The model never receives the unchosen answer.
    choices = torch.stack(
        [torch.randint(2, (64,), generator=torch.Generator().manual_seed(s + 13000)) for s in mod.SEEDS]
    )
    ix = 2 * (torch.arange(64) // 2) + choices
    return Episodes(*(x[torch.arange(len(mod.SEEDS))[:, None], ix] for x in vars(first).values()))


def main() -> None:
    torch.set_num_threads(1)
    start = perf_counter()
    data = mod.keys()
    first = mod.interventions()
    test = simulator(False, WORDS, mod.SEEDS, 26407)
    later = simulator(True, WORDS, mod.SEEDS).subset(slice(0, 64))
    random = reschedule(first)
    opposing = (random.start[:, ::2] != random.start[:, 1::2]).sum(1)
    results = {}
    original = json.loads(mod.OUT.read_bytes())
    for kind in ('live', 'static'):
        features = mod.features(data, kind)
        gap = float((general(features, first) - mod.ridge(features, first)).abs().max())
        assert gap < 1e-10
        record, _ = mod.educate(features, first, later, test, solver=general)
        ref = original['runs'][kind]
        assert record['final']['means'] == ref['final']['means']
        randomized, _ = mod.educate(features, random, later, test, solver=general)
        delta = {
            stage: {
                m: compare(
                    (
                        torch.tensor(v, dtype=torch.double)
                        - torch.tensor(randomized[stage]['students'][m], dtype=torch.double)
                    ).numpy()
                )
                for m, v in record[stage]['students'].items()
            }
            for stage in ('stage1', 'final')
        }
        results[kind] = dict(random=randomized, paired_minus_random=delta, equivalence=gap)
        print(kind, [(s, m, delta[s][m]) for s in delta for m in ('natural', 'quartet')])
    OUT.write_text(
        json.dumps(
            dict(
                source=sha256(mod.OUT.read_bytes()).hexdigest(),
                plan=sha256(PLAN.read_bytes()).hexdigest(),
                runs=results,
                opposing=opposing.tolist(),
                seconds=perf_counter() - start,
            ),
            allow_nan=False,
        )
        + '\n'
    )


if __name__ == '__main__':
    main()
