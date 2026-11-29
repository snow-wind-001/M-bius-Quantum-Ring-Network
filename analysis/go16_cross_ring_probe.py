"""Measure one-step cross-ring state responses on the held-out Go16 game prefixes."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import go16_coaching as coaching
from mqr.go import GoBoard
from mqr.temporal import TemporalMQRState


@torch.inference_mode()
def measure(seed: int) -> dict:
    """Return unit-impulse gains in [destination ring, source ring] order, on CPU."""
    data = coaching.load(coaching.OUT / f"go16_coaching_{seed}.json")
    snapshot = torch.load(coaching.CACHE / f"orth_active-{seed}.pt", map_location="cpu",
                          weights_only=True)
    if snapshot["source"] != data["source"]:
        raise ValueError(f"Checkpoint and probe provenance differ for seed {seed}")
    agent, encoder = coaching.study.build(seed, "spatial")
    agent.load_state_dict(snapshot["agent"])
    agent.eval()
    generator = torch.Generator().manual_seed(104729 + seed)
    core = agent.core
    expected = 1 - core.leak_rates.cpu().double()
    count = len(expected)
    off_diagonal = ~torch.eye(count, dtype=torch.bool)
    max_gain = torch.zeros(count, count, dtype=torch.float64)
    diagonal_error = 0.
    off_diagonal_nonzeros = 0
    own_nonzeros = 0
    picks_reproduced = 0
    rows = data["probe_rows"]
    predictions = data["arms"]["orth_active"]["diagnostics"]["probe"]
    for row, reference in zip(rows, predictions, strict=True):
        board = GoBoard(10, komi=5.5)
        state = core.zero_state(1, device=torch.device("cpu"), dtype=torch.float32)
        for move in row["history"]:
            _, state = core.forward_step(encoder.encode_board(board), state=state)
            board.play(move)
        x = encoder.encode_board(board)
        latent, ordinary = core.forward_step(x, state=state)
        legal = row["legal"]
        scores = agent._query_output(latent, ordinary, x).policy_logits[0]
        picks_reproduced += int(legal[int(scores[legal].argmax())] == reference["pick"])
        for source, previous in enumerate(state.rings):
            impulse = torch.randn(previous.shape, generator=generator, dtype=previous.dtype)
            impulse /= impulse.norm()
            perturbed = list(state.rings)
            perturbed[source] = previous + impulse
            _, changed = core.forward_step(x, state=TemporalMQRState(tuple(perturbed)))
            gains = torch.stack([(a - b).double().norm() for a, b in
                                 zip(changed.rings, ordinary.rings, strict=True)])
            max_gain[:, source] = torch.maximum(max_gain[:, source], gains)
            diagonal_error = max(diagonal_error, abs(float(gains[source] - expected[source])))
            own_nonzeros += int(gains[source] > 0)
            off_diagonal_nonzeros += int(torch.count_nonzero(gains[off_diagonal[:, source]]))
    return dict(seed=seed, positions=len(rows), baseline_picks_reproduced=picks_reproduced,
                impulses=len(rows) * count, nonzero_same_ring=own_nonzeros,
                off_diagonal_tests=len(rows) * count * (count - 1),
                nonzero_off_diagonal=off_diagonal_nonzeros,
                max_off_diagonal_norm=float(max_gain[off_diagonal].max()),
                expected_diagonal=expected.tolist(), max_diagonal_abs_error=diagonal_error,
                max_l2_by_destination_and_source=max_gain.tolist())


def main() -> None:
    torch.set_num_threads(1)
    records = [measure(seed) for seed in coaching.study.go.SEEDS]
    totals = {key: sum(r[key] for r in records) for key in
              ("positions", "baseline_picks_reproduced", "impulses", "nonzero_same_ring",
               "off_diagonal_tests", "nonzero_off_diagonal")}
    totals["max_off_diagonal_norm"] = max(r["max_off_diagonal_norm"] for r in records)
    totals["max_diagonal_abs_error"] = max(r["max_diagonal_abs_error"] for r in records)
    result = dict(arm="orth_active", device="cpu", dtype="float32", rng_seed_offset=104729,
                  intervention="Unit L2 impulse in one preceding ring, holding the current board fixed",
                  total=totals, seeds=records)
    coaching.save(coaching.OUT / "go16_cross_ring_probe.json", result)
    print(totals)


if __name__ == "__main__":
    main()
