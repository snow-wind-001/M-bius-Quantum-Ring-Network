"""E34 Taskmaster WOZ. Hold messages and embeddings in memory, export only aggregates."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.harbor_real_source import OLD, RIDE, TRANSFER, candidates, select
from experiments.prism_real_source import FINGERPRINT, URL, download

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "analysis/harbor_real_plan.md"
LOCK = "2ad03c6451680e1d5e87f7d41793c04d2b7529d4e1c112e6711236a33eb60de6"
OUT = ROOT / "analysis/results/harbor_real.json"
N = 12


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("E34 protocol: " + message)


def data(raw: bytes) -> tuple:
    """One dialogue per label. The destination/source contrast is exactly turn-matched."""
    check(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "plan")
    check(sha256(raw).hexdigest() == FINGERPRINT, "source")
    all_rows, old_ids, old_pairs = candidates(raw)
    rows = [x for x in all_rows if len(x[3]) >= 4]
    selected, sizes = select(rows)
    texts, labels, ids, pairs = [], [], set(), set()
    rng = np.random.default_rng(3402)
    invert = rng.permutation(np.arange(N) % 2)
    streams = []
    audit = {}

    def add(r: tuple, y: int) -> int:
        check(r[1] not in ids and r[1] not in old_ids and r[2] not in pairs and r[2] not in old_pairs,
              "repeated dialogue or exchange")
        ids.add(r[1])
        pairs.add(r[2])
        labels.append(y)
        texts.append(r[3])
        return len(labels) - 1

    for i in range(N):
        lessons = []
        for group in ((OLD[0],), (OLD[1],), TRANSFER):
            train, quiz = [], []
            for role in group:
                for y, field in enumerate(role):
                    part = selected[field][4 * i:4 * i + 4]
                    check(len(part) == 4, "coverage")
                    train.extend(add(r, y) for r in part[:2])
                    quiz.extend(add(r, y) for r in part[2:])
            lessons.append((train, quiz))
        train, quiz = [], []
        for j, (a, b) in enumerate(selected["pairs"][10 * i:10 * i + 10]):
            check((a[0], b[0]) == RIDE and len(a[3]) == len(b[3]), "matched position")
            count = str(len(a[3]))
            audit[count] = audit.get(count, 0) + 1
            part = train if j < 4 else quiz
            part.extend((add(a, int(invert[i])), add(b, 1 - int(invert[i]))))
        lessons.append((train, quiz))
        check(len(train) == 8 and len(quiz) == 12, "ride counts")
        streams.append([(rng.permutation(t), rng.permutation(q)) for t, q in lessons])
    order = np.concatenate([v for stream in streams for pair in stream for v in pair])
    check(np.array_equal(np.sort(order), np.arange(len(texts))), "reuse")
    info = dict(total=len(texts), excluded_previous=len(old_ids), distinct_dialogues=len(ids),
                distinct_pairs=len(pairs), e33_dialogue_overlap=len(old_ids & ids),
                e33_pair_overlap=len(old_pairs & pairs), candidates=sizes, ride_pair_positions=audit,
                split=sha256(order.tobytes() + invert.tobytes()).hexdigest(),
                lengths=np.quantile([len(x) for x in texts], [0, .5, 1]).tolist())
    return texts, np.array(labels), streams, info


def encode(texts: list) -> tuple[dict, dict]:
    """Independent role-specific single turns and a full causal prefix for the same target."""
    import gc
    import torch
    from experiments.bridge_minicpm import sha256 as file_digest
    from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen

    def line(turn: tuple) -> str:
        return f"{turn[0].title()}: {turn[1]}\n"

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    started = perf_counter()
    model, tokenizer = load_frozen(DEFAULT_MODEL, "cuda")
    tokenizer.padding_side = "left"
    trailer = "Information provided:"
    full = ["".join(map(line, row)) + trailer for row in texts]
    empty = [line((role, "")) + trailer for role in ("USER", "ASSISTANT")]
    parts = [[line(t) + trailer for t in row[-4:]] for row in texts]
    prompts = sorted(set(full + empty + sum(parts, [])), key=lambda s: (len(s), s))
    ids = {p: i for i, p in enumerate(prompts)}
    hidden = []
    n_tokens = 0
    for i in range(0, len(prompts), 16):
        tok = tokenizer(prompts[i:i+16], padding=True, return_tensors="pt").to(model.device)
        mask = tok.attention_mask
        pos = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
        n_tokens += int(mask.sum())
        with torch.inference_mode():
            z = model.model(input_ids=tok.input_ids, attention_mask=mask, position_ids=pos,
                            use_cache=False, output_hidden_states=True, return_dict=True)
            hidden.append(z.hidden_states[18][:, -1].cpu().numpy())
            del z
    checkpoint = file_digest(DEFAULT_MODEL / "model.safetensors")
    meta = dict(encoded=len(prompts), tokens=n_tokens, checkpoint=checkpoint, torch=torch.__version__,
                device=torch.cuda.get_device_name(), parameters=sum(p.numel() for p in model.parameters()),
                peak_bytes=torch.cuda.max_memory_allocated(), elapsed_s=perf_counter() - started)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    h = np.vstack(hidden).astype(float)
    meta["representation"] = sha256(h.tobytes()).hexdigest()
    raw = h[[[ids[p] for p in pair] for pair in parts]]
    base = h[[[ids[empty[int(t[0] == "ASSISTANT")]] for t in row[-4:]] for row in texts]]
    seq = h[[ids[p] for p in full]] - h[ids[empty[0]]]

    def unit(x):
        lengths = np.linalg.norm(x, axis=-1, keepdims=True)
        check(np.all(lengths > 0), "signal")
        return x / lengths
    print("Qwen", meta["tokens"], "tokens in", round(meta["elapsed_s"], 1), "s", flush=True)
    return dict(turns=unit(raw - base), full=unit(seq)[:, None, :]), meta


def interval(v: np.ndarray, draws: np.ndarray) -> list:
    check(v.shape == (N,), "cluster")
    means = v[draws].mean(1)
    return [float(v.mean()), *np.quantile(means, [.025, .975]).tolist()]


def threshold(a: np.ndarray, b: np.ndarray) -> dict:
    both = (a[:, 0] < .8) & (b[:, 0] < .8)
    ok = a >= .8
    ever = np.maximum.accumulate(ok, axis=1)
    return dict(current=ok.sum(0).tolist(), ever=ever.sum(0).tolist(),
                both_below=int(both.sum()), ever_common=ever[both].sum(0).tolist(),
                never=int((~ever[:, -1]).sum()))


def manual(texts: list, labels: np.ndarray, streams: list) -> dict:
    """E33 fixed cue list. Map direction to this student's unknown target code by paid votes."""
    from analysis.prism_real_check import cues
    raw = np.array([cues(row[-2][1].lower()) for row in texts])
    values = []
    counts = []
    for stream in streams:
        paid, quiz = stream[3]
        q = raw[quiz]
        stages = []
        seen = []
        for k in range(9):
            score = raw[paid[:k]]
            sign = np.where(score == 0, 0, np.where(score - 1 == labels[paid[:k]], 1, -1)).sum()
            predicted = np.where((q == 0) | (sign == 0), 0, np.where(sign > 0, q - 1, 2 - q))
            stages.append((predicted == labels[quiz]).mean())
            seen.append(int(((q > 0) & (sign != 0)).sum()))
        counts.append(seen)
        values.append(stages)
    return dict(classified=np.sum(counts, axis=0).tolist(), default_label=0,
                accuracy=np.mean(values, axis=0).tolist())


def analyze(payload: tuple, features: dict) -> tuple[dict, dict]:
    from mqr.studies.harbor_real import prepare, run, turn_memory
    from mqr.studies.prism_real import lexical
    texts, labels, streams, _ = payload
    tic = perf_counter()
    contextual = turn_memory(features["turns"])
    plain = turn_memory(features["turns"], True)
    check(np.array_equal(contextual, plain), "phase")
    utterances = [(speaker + " " + text,) for row in texts for speaker, text in row[-4:]]
    words = turn_memory(lexical(utterances, 1024).reshape(len(texts), 4, 1024))
    times = {"input_processing": perf_counter() - tic}
    draws = np.random.default_rng(3403).integers(0, N, size=(10000, N))
    results = {}
    for task, target in (("ride", 3), ("familiar", 2)):
        truth = np.stack([labels[stream[target][1]] for stream in streams])
        old_truth = np.array([[labels[stream[j][1]] for j in range(2)] for stream in streams])
        curves, arms = {}, {}
        initial = np.array([labels[s[target][0][:4]] for s in streams])
        for key in ("transfer", "fresh", "first", "second", "centre", "query", "uniform", "user",
                    "last", "lag2", "lag3", "pair", "shuffle", "direct", "full", "words", "words_fresh"):
            mode = "fresh" if key == "words_fresh" else key
            x = features["full"] if key == "full" else words if key.startswith("words") else (
                plain if key == "direct" else contextual)
            trials, orig, primary = [], [], []
            branch_started = perf_counter()
            for i, courses in enumerate(streams):
                old = prepare(x, labels, courses, mode, 3450 + i)
                orig.append(np.stack([t.weights for t in old]))
                trials.append(run(x, labels, courses, old, mode, target == 2))
                primary.append(run(x, labels, courses, old, mode, target == 2, budget=4))
            times[f"{task}_{key}"] = perf_counter() - branch_started
            check(all(np.array_equal(t.predictions[:5], p.predictions) for t, p in zip(trials, primary)),
                  "unpaid answers influenced action")
            predicted = np.stack([p.predictions for p in trials])
            accuracy = (predicted == truth[:, None, :]).mean(2)
            curves[key] = accuracy
            before, after, updated = [np.stack([getattr(p, k) for p in primary])
                                      for k in ("old_before", "old_after", "refreshed")]
            arms[key] = dict(accuracy=accuracy.mean(0).tolist(),
                             old=((before < 0.) == old_truth).mean((0, 2)).tolist(),
                             protected=((after < 0.) == old_truth).mean((0, 2)).tolist(),
                             refreshed=((updated < 0.) == old_truth).mean((0, 2)).tolist(),
                             changes=int(((updated < 0.) != (before < 0.)).sum()),
                             drift=float(np.max(np.abs(after - before))),
                             source_weights=np.mean(orig, axis=0).tolist(),
                             weights=np.stack([p.mixtures for p in trials]).mean(0).tolist(),
                             saved=primary[0].saved, active=primary[0].active,
                             actions=sha256(predicted.tobytes()).hexdigest())
        check(arms["transfer"]["actions"] == arms["direct"]["actions"], "array equality")
        a, b = curves["transfer"], curves["fresh"]
        differences = {k: a[:, 4] - v[:, 4] for k, v in curves.items() if k != "transfer"}
        differences.update(full_fresh=a[:, 4] - b[:, 8], full_transfer=a[:, 4] - a[:, 8],
                           eight=a[:, 8] - b[:, 8], benefit_over_open=a[:, 4] - a[:, 0],
                           open=a[:, 0] - b[:, 0],
                           words_transfer=curves["words"][:, 4] - curves["words_fresh"][:, 4])
        stats = {k: interval(v, draws) for k, v in differences.items()}
        passed = stats["fresh"][1] > 0. and min(stats[k][1] for k in ("full_fresh", "full_transfer")) >= -.05
        results[task] = dict(arms=arms, contrasts=stats, pass_joint=passed,
                             four_label_mix=np.bincount(initial.sum(1), minlength=5).tolist(),
                             threshold=dict(student=threshold(a, b), fresh=threshold(b, a)))
    results["ride"]["cues"] = manual(texts, labels, streams)
    check(np.array_equal(curves["transfer"].shape, (N, 9)), "streams")
    return results, times


def execute(payload: tuple, features: dict, meta: dict, verify: bool = False) -> None:
    report, timing = analyze(payload, features)
    encoder = meta.copy()
    timing["peak_bytes"] = encoder.pop("peak_bytes")
    timing["encoder_s"] = encoder.pop("elapsed_s")
    result = dict(plan=LOCK, source=URL, sha256=FINGERPRINT, license="CC BY 4.0",
                  numpy=np.__version__, coverage=payload[-1], encoder=encoder, **report)
    if verify:
        saved = json.loads(OUT.read_text())
        saved.pop("resources")
        check(saved == result, "aggregate mismatch")
    else:
        OUT.write_text(json.dumps(dict(result, resources=timing), indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(verified=verify, contrasts=report["ride"]["contrasts"],
                          ride=report["ride"]["pass_joint"], familiar=report["familiar"]["pass_joint"]),
                     indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    payload = data(download())
    execute(payload, *encode(payload[0]), verify=opts.verify)
