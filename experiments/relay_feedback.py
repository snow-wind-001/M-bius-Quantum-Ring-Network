"""E6 development. Learn through real cross-event frozen Qwen3 write-back."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.bridge_minicpm import EVENT_TEXT, RESULTS, sha256, token_pair
from experiments.bridge_prompts import QUESTIONS
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from mqr.studies.bridge_board import Drill, labels
from mqr.studies.relay_feedback import Engine, Relay, WIDTH, EVENT_CAP, QUESTION_CAP

TASKS = (0, 1, 8)


def inputs(x: np.ndarray, engine: Engine) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.long, device=engine.device)


@torch.no_grad()
def assess(engine: Engine, student: Relay, panel: np.ndarray, mode: str,
           full: bool = False) -> tuple:
    """Read only the frozen publication. No answer is used before generating scores."""
    h, gates, pulses = student.events(engine, inputs(panel, engine), mode)
    out, margins = [], []
    for q in TASKS:
        x = student.score(h, engine.context[q])
        logits = engine.answer(x, q, full=full)
        ab = logits[:, engine.ab] if full else logits
        margin = ab[:, 0]-ab[:, 1]
        margins.append(margin)
        y = inputs(labels(panel, q), engine)
        row = dict(q=q, accuracy=float(((margin >= 0) == (y > 0)).float().mean()),
                   loss=float(F.softplus(-margin*y).mean()), avg_margin=float((margin*y).mean()))
        if full:
            winner = logits.argmax(1)
            expected = inputs(np.array(engine.ab), engine)[(y < 0).long()]
            row.update(full_top1=float((winner == expected).float().mean()),
                       ab_mass=float(logits.softmax(1)[:, engine.ab].sum(1).mean()))
        out.append(row)
    meta = dict(tasks=out, gates=[float(g.mean()) for g in gates],
                pulse_l2=[float(p.norm(dim=1).mean()) for p in pulses])
    return meta, torch.stack(margins), h


def norm(x: torch.Tensor | None) -> float:
    return float(x.detach().norm()) if x is not None else 0.


def learn(engine: Engine, student: Relay, mode: str, drill: Drill, moves: np.ndarray,
          q: int, opt: torch.optim.Optimizer) -> dict:
    """One update for 16 previously unlabelled four-move histories."""
    opt.zero_grad(set_to_none=True)
    h, gates, pulses = student.events(engine, inputs(moves, engine), mode)
    score = student.score(h, engine.context[q])
    logits = engine.answer(score, q)
    actions = (1-2*logits.detach().argmax(1)).cpu().numpy()
    rewards = drill.act(moves, actions, q)
    y = inputs(np.where(rewards, actions, -actions), engine)
    loss = F.cross_entropy(logits, (y < 0).long())
    loss.backward()
    raw = dict(mapping=norm(student.mapping.grad), gate=norm(student.gate.grad),
               readout=norm(student.readout.grad), injected=[norm(p.grad) for p in pulses])
    if mode == "cut" and (raw["mapping"] or raw["gate"]):
        raise RuntimeError("Unwanted gradient across the cut")
    before = [p.detach().clone() for p in student.parameters()]
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    change = {k: norm(p-b) for (k, p), b in zip(student.named_parameters(), before)}
    return dict(q=q, correct=int(rewards.sum()), loss=float(loss.detach()),
                grad=raw, step=change, gates=[float(g.detach().mean()) for g in gates])


def run(engine: Engine, seed: int, mode: str) -> dict:
    """Match initialization, layouts and label schedule across both training arms."""
    drill = Drill(seed)
    progress, terminal = [np.vstack([drill.draw() for _ in range(4)]) for _ in range(2)]
    batches = [[drill.draw() for _ in range(4)] for q in TASKS]
    student = Relay(seed).to(engine.device)
    initial = deepcopy(student)
    opt = torch.optim.Adam([dict(params=[student.mapping, student.gate], lr=.03),
                            dict(params=[student.readout], lr=.05)])
    trace, updates = [], []
    for phase, q in enumerate(TASKS):
        for batch in batches[phase]:
            updates.append(learn(engine, student, mode, drill, batch, q, opt))
        trace.append(assess(engine, student, progress, mode)[0])
    if not all(p.grad is None and not p.requires_grad for p in engine.model.parameters()):
        raise RuntimeError("Unexpected backbone learning")
    if mode == "live" and not any(u['grad']['injected'][0] > 0 for u in updates):
        raise RuntimeError("No gradient from the future question to move two")
    result, base, hidden = assess(engine, student, terminal, mode, True)
    alternatives = {}
    if mode == "live":
        for case in ("cut", "cut2", "mute", "half", "raw_residual", "reset"):
            other = student
            if case == "reset":
                other = deepcopy(student)
                other.mapping = initial.mapping
                other.gate = initial.gate
            res, pair, h = assess(engine, other, terminal, "live" if case == "reset" else case, True)
            res.update(flips=((base >= 0) != (pair >= 0)).sum(1).tolist(),
                       abs_delta=(base-pair).abs().mean(1).tolist(),
                       hidden_change=float((h-hidden).norm(dim=1).mean()))
            alternatives[case] = res
            if case == "cut":
                cut_score = pair
            if case == "mute":
                res["cut_vs_mute_max_abs"] = float((cut_score-pair).abs().max())
                res["cut_vs_mute_flips"] = int(((cut_score >= 0) != (pair >= 0)).sum())
    return dict(seed=seed, trained=mode, progress=trace, endpoint=result, updates=updates,
                manifest=hashlib.sha256(np.vstack([progress, terminal, *sum(batches, [])])
                                        .astype("<i8").tobytes()).hexdigest(),
                ablations=alternatives, parameters=sum(p.numel() for p in student.parameters()))


def summary(rows: list) -> dict:
    out = {}
    for name in ("live", "cut_train", *rows[0]["ablations"]):
        selected = [r for r in rows if r["trained"] == ("cut" if name == "cut_train" else "live")]
        ablated = name not in ("live", "cut_train")
        sets = [r["ablations"][name] if ablated else r["endpoint"] for r in selected]
        result = {field: np.mean([[t[field] for t in s["tasks"]] for s in sets], axis=0).tolist()
                  for field in ("accuracy", "full_top1", "ab_mass", "loss", "avg_margin")}
        if ablated:
            result["flips"] = np.sum([s["flips"] for s in sets], axis=0).tolist()
            result["abs_delta"] = np.mean([s["abs_delta"] for s in sets], axis=0).tolist()
        else:
            result["after_abc"] = np.mean([[[t["accuracy"] for t in mark["tasks"]]
                                           for mark in r["progress"]] for r in selected], axis=0).tolist()
            result["online"] = (np.array([[u["correct"] for u in r["updates"]] for r in selected])
                                .reshape(-1, 3, 4).mean(axis=(0, 2))/16).tolist()
        out[name] = result
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    start = time.perf_counter()
    model, tokenizer = load_frozen(DEFAULT_MODEL, "cuda")
    _, ab = token_pair(tokenizer, QUESTIONS[:12])
    engine = Engine(model, tokenizer, EVENT_TEXT, QUESTIONS[:12], ab.tolist())
    rows = []
    for seed in range(5601, 5602 if args.pilot else 5605):
        for mode in ("live", "cut"):
            rows.append(run(engine, seed, mode))
            print(seed, mode, [r["accuracy"] for r in rows[-1]["endpoint"]["tasks"]],
                  time.perf_counter()-start, flush=True)
        assert rows[-2]["manifest"] == rows[-1]["manifest"]
    out = dict(seeds=sorted({r["seed"] for r in rows}), tasks=TASKS, width=WIDTH,
               pulse_caps=[EVENT_CAP, QUESTION_CAP], answer_tokens=engine.ab,
               diagnostics=engine.diagnostics, flows=rows, summary=summary(rows),
               peak_allocated=torch.cuda.max_memory_allocated(), seconds=time.perf_counter()-start,
               torch=torch.__version__, gpu=torch.cuda.get_device_name(),
               model_sha256=sha256(DEFAULT_MODEL/"model.safetensors"),
               code={str(p): sha256(p) for p in (Path("experiments/relay_feedback.py"),
                   Path("mqr/studies/relay_feedback.py"), Path("mqr/studies/bridge_board.py"))})
    path = RESULTS / ("relay_feedback_pilot.json" if args.pilot else "relay_feedback.json")
    path.write_text(json.dumps(out, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
