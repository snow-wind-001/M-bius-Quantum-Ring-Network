"""Post hoc unlabeled scaling check. No optimizations or decisions."""
from __future__ import annotations

import json

import torch

from experiments.harbor_feedback import ROOT, DEFAULT_MODEL, load_frozen, build, lesson, setup
from experiments.harbor_real import data, download


@torch.no_grad()
def scaling(model, tokenizer, payload: tuple) -> dict:
    """Use the 96 ride support dialogues, no label or exam features enter the statistic."""
    rows = {a: [] for a in (.05, .025, .0125, .00625)}
    for first in (0, 4, 8):
        streams = payload[2][first:first+4]
        e, _ = build(model, tokenizer, payload[0], streams)
        ids = lesson(streams, 3, model.device)[0]
        theta = e.clean.new_zeros(4, 1027)
        mute = e.features(ids, theta, "mute")
        for a in rows:
            live = e.features(ids, theta, "live", pulse=a)
            cut = e.features(ids, theta, "cut", pulse=a)
            rows[a].extend(torch.stack([(live-cut).norm(dim=-1),
                                        (cut-mute).norm(dim=-1)], dim=-1).mean(dim=1).tolist())
        del e
    return {"split": payload[-1]["split"], "support": 96, "units": ["live-cut", "cut-mute"],
            "per_student": rows}


def export(report: dict) -> None:
    path = ROOT / "analysis/results/harbor_feedback_scale.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    setup()
    examples = data(download())
    export(scaling(*load_frozen(DEFAULT_MODEL, "cuda"), examples))
