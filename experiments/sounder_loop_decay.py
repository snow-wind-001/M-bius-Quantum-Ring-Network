"""Post hoc localization of the long-stream failure, no model selection."""

from __future__ import annotations

from hashlib import sha256
import json

import torch

from experiments.sounder_loop_adapt import (
    SEEDS,
    OUT as FIT,
    keys,
    features,
    interventions,
    educate,
    bank,
)
from experiments.sounder_loop_train import report
from mqr.studies.sounder_loop import simulator, predict, Episodes, NATURAL
from mqr.studies.sounder_loop_fresh import WORDS

OUT = FIT.with_name('sounder_loop_decay.json')


def eliminate_middle(test: Episodes) -> Episodes:
    """Evaluator only. Remove all and only the known refusals between first and final."""
    keep = 4 * NATURAL
    rows = Episodes(*(a.clone() for a in vars(test).values()))
    t = rows.length[:, keep:] - 1
    for block in (rows.message, rows.proposal):
        block[:, keep:, 1] = block[:, keep:].gather(-1, t.unsqueeze(-1)).squeeze(-1)
    rows.length[:, keep:] = 2
    return rows


def main() -> None:
    torch.set_num_threads(1)
    first = interventions()
    late = simulator(True, WORDS, SEEDS).subset(slice(0, 64))
    test = simulator(False, WORDS, SEEDS, 26407)
    short = eliminate_middle(test)
    original = json.loads(FIT.read_bytes())
    results = {}
    for kind in ('live', 'end', 'cut', 'static'):
        x = features(keys(), kind)
        repeat, w = educate(x, first, late, test)
        assert repeat['final']['means'] == original['runs'][kind]['final']['means']
        g = bank(x, w)
        hard = (g > 0.5).double()
        cases = {}
        for name, prob, items in (('base', g, test), ('hard', hard, test), ('elide', g, short)):
            scores = report(predict(prob, items), items)
            cases[name] = scores
            print(
                kind,
                name,
                *(round(scores['means'][m] * 100, 2) for m in ('natural', 'quartet', 'q2', 'q4', 'q8')),
            )
        results[kind] = cases
    OUT.write_text(
        json.dumps(dict(source=sha256(FIT.read_bytes()).hexdigest(), results=results), allow_nan=False)
        + '\n'
    )


if __name__ == '__main__':
    main()
