"""Re-encode one held-out student's successive messages on device, without a feature lookup."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch

from experiments.shoal_loop_views import NULLS
from experiments.sounder_loop_adapt import OUT as FIT, SEEDS, bank, features, keys
from experiments.sounder_loop_order import Relative, extract
from mqr.studies.sounder_loop import NATURAL, predict, simulator, step
from mqr.studies.sounder_loop_fresh import WORDS, texts

OUT = FIT.with_name('sounder_loop_trace.json')


def replay() -> dict:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    data = json.loads(FIT.read_bytes())
    weights = torch.tensor(data['runs']['live']['sample_weights'], dtype=torch.float64)[None]
    check = simulator(False, WORDS, SEEDS, 26407)
    ids = [NATURAL * i for i in range(4)] + list(range(4 * NATURAL, 4 * NATURAL + 4))
    ref = predict(bank(features(keys(), 'live'), weights), check, record=True)
    t0 = perf_counter()
    engine = Relative()
    loaded = perf_counter()
    neutral, _ = engine.measure_many(list(NULLS))
    calibration_cost = engine.cost
    begin = perf_counter()
    records = []
    for i in ids:
        prior = torch.eye(3, dtype=torch.float64)[check.start[0, i]].view(1, 1, 3)
        sequence = []
        for t in range(int(check.length[0, i])):
            message = texts()[int(check.message[0, i, t])]
            proposed = check.proposal[0, i, t].reshape(1, 1)
            hidden, _ = engine.rows([message])
            x = extract(neutral, hidden).cpu()
            rates = bank(features(x, 'live'), weights)[0, 0, int(proposed)].reshape(1, 1, 3)
            after = step(prior, rates, proposed)
            delta = float((after[0, 0] - ref[0, i, t + 1]).abs().max())
            sequence.append(
                dict(
                    message=message,
                    proposed=int(proposed),
                    prior=prior.flatten().tolist(),
                    take=rates.flatten().tolist(),
                    after=after.flatten().tolist(),
                    error=delta,
                )
            )
            prior = after
        records.append(
            dict(
                item=i,
                turns=sequence,
                choice=int(prior.argmax()),
                reference=int(ref[0, i, -1].argmax()),
                target=int(check.target[0, i]),
            )
        )
    assert all(r['choice'] == r['reference'] for r in records)
    maximum = max(u['error'] for r in records for u in r['turns'])
    assert maximum < 0.002
    return dict(
        source=sha256(FIT.read_bytes()).hexdigest(),
        records=records,
        peak_error=maximum,
        cost=engine.cost,
        calibration_cost=calibration_cost,
        init=loaded - t0,
        calibration=begin - loaded,
        seconds=perf_counter() - begin,
    )


if __name__ == '__main__':
    result = replay()
    OUT.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False) + '\n')
    print({k: v for k, v in result.items() if k != 'records'})
