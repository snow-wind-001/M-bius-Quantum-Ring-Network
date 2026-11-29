"""After training, isolate which event the conditional readout selects on sealed histories."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.go18_verify import interval
from analysis.go19_verify import independent_facts
from experiments import go19_interventions as run
from mqr.studies.go19_learning import measures
from mqr.studies.go19_roles import READOUT_SEEDS, WIDTH, reveal


def components(model, moves: torch.Tensor):
    logits, states = model(moves, return_state=True)
    features = sum(slot.read(state) for slot, state in zip(model.slots, states, strict=True))
    net = model.decision
    weights = net.selector(features[:, 2]).sigmoid().flatten()
    event = net.event(features[:, :2]).squeeze(-1)
    gain, bias = net.interpret(features[:, 3]).unbind(dim=-1)
    restored = (event[:, 0].lerp(event[:, 1], weights)) * gain + bias
    torch.testing.assert_close(restored, logits)
    facts = torch.tensor([independent_facts(row)[1] for row in moves.tolist()])
    return logits, weights, event, gain, bias, facts


@torch.no_grad()
def probe(model, quartets: torch.Tensor, old: torch.Tensor) -> dict:
    moves = quartets.reshape(-1, WIDTH)
    logits, weights, event, gain, bias, facts = components(model, moves)
    q, z = facts[:, :2].T
    hard = (weights > 0.5).long()
    y = reveal(moves).labels
    result = {}
    for name, idx in (("hard_learned", hard), ("true_query", q), ("swapped_query", 1 - q)):
        forced = event.gather(1, idx[:, None]).flatten() * gain + bias
        result[name] = measures(forced, y)
    result["deployed"] = measures(logits, y)
    result["correct_route"] = float((hard == q).double().mean())
    result["weight_on_target"] = float(torch.where(q.bool(), weights, 1 - weights).double().mean())
    # Event polarity is arbitrary. Determine it and a midpoint using the paid old examples only.
    _, _, old_event, _, _, old_facts = components(model, old.reshape(-1, WIDTH))
    values = old_event.gather(1, old_facts[:, :1]).flatten()
    lo, hi = [values[old_facts[:, 2] == a].double().mean().item() for a in (0, 1)]
    polarity = 1 if hi >= lo else -1
    target_value = event.gather(1, q[:, None]).flatten()
    grid = target_value.reshape(-1, 2, 2)
    result["event_order"] = float((polarity * (grid[:, 1] - grid[:, 0]) > 0).double().mean())
    result["interpret_sign"] = float((gain.sign() * polarity == (1 - 2 * z)).double().mean())
    order = grid[:, 1] - grid[:, 0]
    is_right = (logits > 0) == y.bool()
    result["event_increases"] = [
        float((order[q.reshape(-1, 4)[:, 0] == i] > 0).double().mean()) for i in (0, 1)
    ]
    result["positive_gain"] = [float((gain[z == i] > 0).double().mean()) for i in (0, 1)]
    result["diagonal"] = float(is_right[q == z].double().mean())
    result["off_diagonal"] = float(is_right[q != z].double().mean())
    result["old_value_separation"] = hi - lo
    result["true_query_and_interpret"] = measures((1 - 2 * z) * polarity * (target_value - (lo + hi) / 2), y)
    return result


def main() -> None:
    torch.set_num_threads(1)
    rows = []
    for seed in READOUT_SEEDS:
        cases = run.restore(run.CACHE / f"formal-{seed}.pt")["sealed"]
        model = run.restore(run.CACHE / f"conditional_pair-{seed}.pt")["final"].model
        old = run.restore(run.CACHE / f"stream-{seed}.pt")["prior"]
        rows.append(probe(model, cases, old))
    kinds = ("deployed", "hard_learned", "true_query", "swapped_query", "true_query_and_interpret")
    run.save(
        run.OUT / "go19_readout_probe.json",
        dict(
            seeds=READOUT_SEEDS,
            rows=rows,
            average={
                k: {m: interval(v[k][m] for v in rows) for m in ("invariant", "flip", "all_four", "accuracy")}
                for k in kinds
            },
            route=interval(v["correct_route"] for v in rows),
            target_weight=interval(v["weight_on_target"] for v in rows),
            event_order=interval(v["event_order"] for v in rows),
            interpret_sign=interval(v["interpret_sign"] for v in rows),
            diagonal=interval(v["diagonal"] for v in rows),
            off_diagonal=interval(v["off_diagonal"] for v in rows),
            true_query_effect={
                m: interval(v["true_query"][m] - v["deployed"][m] for v in rows)
                for m in ("invariant", "flip", "all_four", "accuracy")
            },
        ),
    )


if __name__ == "__main__":
    main()
