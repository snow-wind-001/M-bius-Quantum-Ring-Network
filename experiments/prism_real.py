"""E33 public TM-1 WOZ. Neither the utterances nor their activations are saved."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.prism_real_source import URL, FINGERPRINT, allocate, audit, corpus, download

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "analysis/prism_real_plan.md"
LOCK = "9f3ba612feff7835219a93fe2509c05343186b46fce5979a98cf914a42c165d4"
OUT = ROOT / "analysis/results/prism_real.json"
PEOPLE = 16
VIEWS = ("context", "user", "assistant")


def require(test: bool, message: str) -> None:
    if not test:
        raise ValueError("E33: " + message)


def schedule(raw: bytes) -> tuple:
    """Disjoint dialogues and normalized contexts, randomized within each role."""
    require(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "plan changed")
    require(sha256(raw).hexdigest() == FINGERPRINT, "source")
    selected, sizes = allocate(corpus(raw), PEOPLE)
    require(all(a == b for _, _, a, b in sizes.values()), "coverage")
    records = [row for key in sorted(selected) for row in selected[key]]
    require(len(records) == len({u[1] for u in records}) == len({u[2] for u in records})
            == PEOPLE * 72, "dialogue leakage")
    rng = np.random.default_rng(3302)
    assigned = []
    offset = 0
    for stage in range(3):
        train, exam = [], []
        for label in range(2 if stage != 2 else 3):
            count = len(selected[stage, label])
            block = np.arange(offset, offset + count).reshape(PEOPLE, -1)
            offset += count
            n = 8 if stage < 2 else (4 if label == 0 else 2)
            train.append(block[:, :n])
            exam.append(block[:, n:])
        paired = []
        for items in (train, exam):
            ids = np.concatenate(items, axis=1)
            for row in ids:
                rng.shuffle(row)
            paired.append(ids)
        assigned.append(paired)
    labels = np.array([r[0][1] for r in records])
    all_ids = np.concatenate([v.ravel() for pair in assigned for v in pair])
    require(np.array_equal(np.sort(all_ids), np.arange(len(records))), "overlapping split")
    examples = [(r[3], r[4]) for r in records]
    info = dict(coverage={k: list(v) for k, v in sizes.items()}, used=len(records), source=FINGERPRINT,
                dialogues=audit(raw)["conversations"], normalized_pairs=len({r[2] for r in records}),
                user_only_unique=len({r[2][1] for r in records}),
                assistant_only_unique=len({r[2][0] for r in records}),
                split=sha256(all_ids.tobytes()).hexdigest())
    return examples, labels, assigned, info


def template(a: str, b: str, view: str) -> str:
    first = f"Assistant: {a}\n" if view != "user" else ""
    second = f"User: {b}\n" if view != "assistant" else ""
    return first + second + "Information provided:"


def encode(examples: list) -> tuple[dict, dict]:
    """Frozen layer-18 representation, each message pair encoded separately."""
    import torch
    from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
    from experiments.bridge_minicpm import sha256 as file_digest

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    tic = perf_counter()
    model, tokenizer = load_frozen(DEFAULT_MODEL, "cuda")
    tokenizer.padding_side = "left"
    result, digests, prompt_stats = {}, {}, {}
    for view in VIEWS:
        texts = [template("", "", view)] + [template(a, b, view) for a, b in examples]
        unique = sorted(set(texts), key=lambda s: (len(s), s))
        lookup = {s: i for i, s in enumerate(unique)}
        pooled = []
        tokens = 0
        for i in range(0, len(unique), 32):
            tok = tokenizer(unique[i:i + 32], padding=True, return_tensors="pt").to(model.device)
            mask = tok.attention_mask
            pos = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
            tokens += int(mask.sum())
            with torch.inference_mode():
                out = model.model(input_ids=tok.input_ids, attention_mask=mask, position_ids=pos,
                                  use_cache=False, output_hidden_states=True, return_dict=True)
                pooled.append(out.hidden_states[18][:, -1].cpu().numpy())
                del out
        h = np.vstack(pooled)[[lookup[s] for s in texts]].astype(float)
        h = h[1:] - h[:1]
        norms = np.linalg.norm(h, axis=1, keepdims=True)
        require(np.all(norms > 0), "empty representation")
        result[view] = h / norms
        digests[view] = sha256(h.tobytes()).hexdigest()
        prompt_stats[view] = dict(unique=len(unique), tokens=tokens)
        print("Encoded", view, tokens, "tokens", round(perf_counter() - tic, 2), "s", flush=True)
    info = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, model="Qwen3-0.6B",
                frozen=sum(p.numel() for p in model.parameters()), prompts=prompt_stats,
                checkpoint=file_digest(DEFAULT_MODEL / "model.safetensors"), digests=digests,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(), elapsed_s=perf_counter() - tic)
    del model
    torch.cuda.empty_cache()
    return result, info


def by_student(streams: list, i: int) -> list:
    return [(a[i], b[i]) for a, b in streams]


def interval(v: np.ndarray, draws: np.ndarray) -> list:
    require(v.shape == (PEOPLE,), "paired statistic")
    sample = v[draws].mean(1)
    return [float(v.mean()), *np.quantile(sample, [.025, .975]).tolist()]


def reached(actual: np.ndarray, ref: np.ndarray) -> dict:
    ok = actual >= .80
    include = ~ok[:, 0] & (ref[:, 0] < .80)
    crossed = np.maximum.accumulate(ok, axis=1)
    return dict(open=int(ok[:, 0].sum()), current=ok.sum(0).tolist(), ever=crossed.sum(0).tolist(),
                n_common=int(include.sum()), common=crossed[include].sum(0).tolist(),
                never_common=int((~crossed[include, -1]).sum()))


def study(examples: list, labels: np.ndarray, assigned: list, features: dict) -> tuple[dict, dict]:
    from mqr.studies.prism_real import lexical, replay

    start = perf_counter()
    features = dict(features, lexical=lexical(examples))
    word_s = perf_counter() - start
    draws = np.random.default_rng(3303).integers(0, PEOPLE, (10000, PEOPLE))
    results, scores, seconds = {}, {}, {}
    target = labels[assigned[2][1]]
    old = np.stack([labels[assigned[k][1]] for k in range(2)], axis=1)
    for arm in ("transfer", "fresh", "mean", "geometry", "first", "second", "anchors", "shuffle",
                "direct", "user", "assistant", "lexical", "fresh_lexical"):
        mode = "fresh" if arm == "fresh_lexical" else "transfer" if arm in features else arm
        view = "lexical" if arm == "fresh_lexical" else arm if arm in features else "context"
        x = features[view]
        started = perf_counter()
        paths = [replay(x, labels, by_student(assigned, i), mode, 3340 + i) for i in range(PEOPLE)]
        seconds[arm] = perf_counter() - started
        trial = [replay(x, labels, by_student(assigned, i), mode, 3340 + i, paid=4) for i in range(PEOPLE)]
        require(all(np.array_equal(v.target[:5], p.target) for v, p in zip(paths, trial)), "budget")
        p = np.stack([r.target for r in paths])
        q = np.stack([r.direction for r in paths])
        address = target[:, None] > 0
        accuracy = (p == target[:, None]).mean(2)
        coarse = ((p > 0) == address).mean(2)
        fine = (((q == target[:, None]) & address).sum(2) / address.sum(2))
        scores[arm] = dict(action=accuracy, role=coarse, fine=fine)
        pre = np.stack([r.old_before for r in trial])
        post = np.stack([r.old_after for r in trial])
        results[arm] = dict(curves={k: v.mean(0).tolist() for k, v in scores[arm].items()},
                            old_initial=((pre < 0.) == old).mean((0, 2)).tolist(),
                            old_final=((post < 0.) == old).mean((0, 2)).tolist(),
                            old_flips=int(((pre < 0.) != (post < 0.)).sum()),
                            drift=max(r.worst_drift for r in trial),
                            committed_bytes=trial[0].final_bytes,
                            max_algorithm_bytes=max(r.working_bytes for r in trial),
                            paid_updates=sum(r.updates for r in trial),
                            digest=sha256(p.tobytes() + q.tobytes()).hexdigest())
    require(results["transfer"]["digest"] == results["direct"]["digest"], "storage counterfactual")
    require(all(np.array_equal(scores["fresh"]["fine"], scores[k]["fine"]) for k in ("mean", "anchors")),
            "fine isolation")
    contrast, threshold = {}, {}
    for metric in ("action", "role", "fine"):
        v = {k: s[metric] for k, s in scores.items()}
        candidate = v["transfer"][:, 4]
        comparisons = {k: candidate - s[:, 4] for k, s in v.items() if k != "transfer"}
        comparisons.update(full_fresh=candidate - v["fresh"][:, 8],
                           full_transfer=candidate - v["transfer"][:, 8],
                           zero_minus_fresh=v["transfer"][:, 0] - v["fresh"][:, 0],
                           gain_over_open=candidate - v["transfer"][:, 0],
                           mean_minus_fresh=v["mean"][:, 4] - v["fresh"][:, 4],
                           lexical_minus_fresh=v["lexical"][:, 4] - v["fresh_lexical"][:, 4])
        contrast[metric] = {k: interval(z, draws) for k, z in comparisons.items()}
        threshold[metric] = {k: reached(v[k], v[r]) for k, r in (("transfer", "fresh"), ("fresh", "transfer"))}
    primary = contrast["action"]
    passed = primary["fresh"][1] > 0 and min(primary[k][1] for k in ("full_fresh", "full_transfer")) >= -.05
    bill = labels[assigned[2][0]][:, :4]
    fee = dict(old_binary=int(PEOPLE * 32), new=int(bill.size), full=int(PEOPLE * 8),
               direction_labels=int((bill > 0).sum()), with_both_directions=int(np.sum(
                   (bill == 1).any(1) & (bill == 2).any(1))))
    return dict(pass_primary=passed, costs=fee, arms=results, contrasts=contrast, n80=threshold), dict(
        lexical_s=word_s, replay_all_prefixes_s=seconds)


def execute(examples: list, labels: np.ndarray, assigned: list, info: dict, features: dict,
            encoding: dict, verify: bool = False) -> None:
    report, timing = study(examples, labels, assigned, features)
    meta = dict(encoding)
    for k in ("peak_gpu_bytes", "elapsed_s"):
        timing[k] = meta.pop(k)
    result = dict(plan=LOCK, url=URL, license="CC BY 4.0", source=info, encoder=meta, numpy=np.__version__,
                  results=report)
    if verify:
        saved = json.loads(OUT.read_text())
        saved.pop("resources")
        require(result == saved, "aggregate fields changed")
    else:
        OUT.write_text(json.dumps(dict(result, resources=timing), allow_nan=False, indent=2) + "\n")
    print(json.dumps(dict(verified=verify, costs=report["costs"], passed=report["pass_primary"],
                          contrasts=report["contrasts"]["action"]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    payload = schedule(download())
    execute(*payload, *encode(payload[0]), verify=opts.verify)
