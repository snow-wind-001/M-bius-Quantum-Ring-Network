"""Post hoc attribution: response to the first edit, recency and an untrained echo rule."""

from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from experiments.buoyant_loop_native import OUT as NATIVE
from experiments.buoyant_loop_slot import OUT as LOCAL
from mqr.studies.buoyant_loop import WORDS, cards, simulator
from mqr.studies.buoyant_loop_corrections import OUT as EXTRA

OUT = NATIVE.with_name('buoyant_loop_diagnose.json')


def probe(ids: list[int], slots: list[int], rows: list, n: int) -> dict:
    out = np.array(ids)
    target = np.array([slots[r.label] for r in rows])
    proposed = np.array([slots[r.events[-1][0]] for r in rows])
    initial = np.array([slots[r.start] for r in rows])
    hit = out == target
    a = out[n:].reshape(3, -1, 2, 2)
    ok = hit[n:].reshape(3, -1, 2, 2)
    return dict(
        ordinary=float(hit[:n].mean()),
        echo=float((out[:n] == proposed[:n]).mean()),
        initial=float((out[:n] == initial[:n]).mean()),
        first_flip=(a[:, :, 0] != a[:, :, 1]).mean(axis=(1, 2)).tolist(),
        final_flip=(a[:, :, :, 0] != a[:, :, :, 1]).mean(axis=(1, 2)).tolist(),
        pair_first=ok.all(axis=2).mean(axis=(1, 2)).tolist(),
        pair_final=ok.all(axis=3).mean(axis=(1, 2)).tolist(),
        quartet=ok.all(axis=(2, 3)).mean(axis=1).tolist(),
    )


def diagnose() -> dict:
    first = json.loads(NATIVE.read_bytes())
    extra = json.loads(EXTRA.read_bytes())
    full = cards(simulator(False, WORDS, (), 26407))
    subset = [full[i * 256 + j] for i in range(4) for j in range(32)]
    subset.extend(full[1024 + i * 512 + j] for i in range(3) for j in range(64))
    slots = first['config']['answers']
    prior = {
        k: probe([v[0] for v in rec['exam']['ids']], slots, full, 1024)
        for k, rec in first['runs'].items()
    }
    prior['echo'] = probe([slots[r.events[-1][0]] for r in full], slots, full, 1024)
    later = {
        k: probe([v[-1] for v in rec['exam']['output']], slots, subset, 128)
        for k, rec in extra['runs'].items()
    }
    local = json.loads(LOCAL.read_bytes())
    pressure = {}
    for key in ('old', 'fresh', 'sealed'):
        g = local[key]
        guesses = np.array(g['output'][96:])
        answers = np.array([slots[2 * ((i // 4) % 2 ^ (i % 4) // 2)] for i in range(64)])
        pressure[key] = dict(
            complete_single=int(np.array(g['hits'][:96]).reshape(16, 6).all(1).sum()),
            first_correct=int((guesses[:, 0] == answers).sum()),
            unchanged=int((guesses[:, :7] == guesses[:, :1]).all(1).sum()),
            correct_through=int((guesses[:, :7] == answers[:, None]).all(1).sum()),
        )
    return dict(
        pressure=pressure,
        prior=prior,
        later=later,
        sources={p.name: sha256(p.read_bytes()).hexdigest() for p in (NATIVE, EXTRA, LOCAL)},
    )


if __name__ == '__main__':
    OUT.write_text(json.dumps(diagnose(), allow_nan=False) + '\n')
