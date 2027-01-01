"""Independent reconstruction of E6 published endpoints on the full Qwen vocabulary."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import numerator_vector, sha256
from experiments.bridge_qwen import DEFAULT_MODEL, head_tensors
from experiments.relay_language import TRAIN, TEST, questions
from experiments.relay_online import CACHE, QUESTIONS, ROOT, OUT, TEST_LAGS, load_inputs, material, run
from mqr.studies.bridge_board import labels
from mqr.studies.relay_student import design

TMP = ROOT / ".external/relay_native.npz"
SOURCE = OUT / "relay_online.json"
SEEDS = range(6501, 6533)
TASKS = ("A", "B", "first", "second")
FAMILIES = ("T0", "H0", "H1", "H2")
INDEX = (0, 3, 4, 5)
SHAPE = (len(SEEDS), 2, 4, 4, 128)
MODES = ("live", "no_base", "clear")
SOURCES = [ROOT / p for p in ("experiments/relay_online.py", "mqr/studies/relay_student.py",
                               "mqr/studies/relay_arena.py")] + [CACHE, QUESTIONS]


def hashes() -> dict:
    return {str(p.relative_to(ROOT)): sha256(p) for p in SOURCES}


def collect() -> None:
    """Regenerate all responses before opening any archived evaluation statistics."""
    frozen = hashes()
    events, prompts = load_inputs()
    meta, rows = [], []
    for seed in SEEDS:
        data = material(seed, events)
        moves, states = data[1]
        for axis in range(2):
            model, record = run(seed, axis, "metric", prompts, data)
            state = states[model.search.selected]
            x, empty = design(state), design(np.zeros_like(state))
            for phase in record["phases"]:
                q = phase["rule"]
                y = labels(moves, q)
                for f in INDEX:
                    query = prompts["cue"][f][q]
                    score = model.score(x, query)
                    action = np.where(score >= 0, 1, -1)
                    assert (action == y).mean() == phase["end"][f]
                    raw = model.score(empty, query)
                    rows.append((np.full(len(y), 12*f+q), y, action,
                                 (score-query.bias)*query.scale,
                                 (raw-query.bias)*query.scale))
            meta.append(record)
        if seed % 8 == 0:
            print("Collected", seed, flush=True)
    if frozen != hashes():
        raise ValueError("Model or data changed while collecting")
    values = {name: np.asarray(a).reshape(SHAPE) for name, a in
              zip(("query", "truth", "action", "live", "clear"), zip(*rows))}
    np.savez(TMP, **values, meta=json.dumps(meta), hashes=json.dumps(frozen))


def reconcile(meta: list, frozen: dict) -> dict:
    """Require exact recorded questions, routing, checkpoints and all endpoint scores."""
    report = json.loads(SOURCE.read_text())
    if frozen != hashes() or not all(report["hashes"][k] == v for k, v in frozen.items()):
        raise RuntimeError("Study signatures differ")
    ref = {(r["seed"], r["axis"]): r for r in report["rows"] if r["arm"] == "metric"}
    if set(ref) != {(s, a) for s in SEEDS for a in range(2)}:
        raise RuntimeError("Unexpected seed schedule")
    for row in meta:
        orig = ref[row["seed"], row["axis"]]
        for key in ("phases", "gate", "cost", "updates", "risks"):
            if row[key] != orig[key]:
                raise RuntimeError(f"Mismatch for {row['seed']} {row['axis']} {key}")
        for key, v in row["metrics"].items():
            if not key.endswith("_us") and v != orig["metrics"][key]:
                raise RuntimeError(key)
    return dict(study_sha256=sha256(SOURCE), streams=len(meta),
                exact_endpoint_cells=len(meta)*4*6, reproduction=frozen)


def offsets(live: np.ndarray, clear: np.ndarray, bias: np.ndarray) -> dict:
    """All values in raw, unnormalized numerator units on the same question rows."""
    return dict(live=live, no_base=live-bias, clear=clear)


@torch.inference_mode()
def score(rows: dict, batch: int = 256) -> tuple:
    """Force the original head and RMSNorm over *all* vocabulary entries for each case."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    w, g, digest = head_tensors(DEFAULT_MODEL, "cuda")
    with np.load(QUESTIONS, allow_pickle=False) as d:
        assert d["text"].tolist() == [questions(f) for f in TRAIN+TEST]
        ids, eps = d["token_ids"], float(d["eps"])
        v = numerator_vector(w, g, ids)
        np.testing.assert_array_equal(v.cpu().numpy(), d["v"])
        hidden = d["question"].reshape(-1, len(v))
        numerator = hidden.astype(float) @ d["v"]
        np.testing.assert_allclose(numerator, (d["base"]*d["scale"]).ravel(), atol=1e-12, rtol=0)
    assert eps == json.loads((DEFAULT_MODEL / "config.json").read_text())["rms_norm_eps"]
    assert sha256(QUESTIONS) == json.loads((OUT / "relay_language_seal.json").read_text())["cache_sha256"]
    norm = Qwen3RMSNorm(len(g), eps=eps).to(device=w.device, dtype=w.dtype).eval()
    norm.weight.copy_(g)
    direction = v / v.dot(v)
    bank = torch.tensor(hidden, device=w.device, dtype=torch.float64)
    query = torch.as_tensor(rows["query"].ravel(), device=w.device)
    pair = torch.as_tensor(ids, device=w.device)
    results, stats = {}, {}
    bias = numerator[rows["query"]]
    for mode, offset in offsets(rows["live"], rows["clear"], bias).items():
        z = torch.tensor(offset.ravel(), device=w.device)
        chunks = []
        for left in range(0, len(z), batch):
            sl = slice(left, left + batch)
            h = bank[query[sl]] + z[sl, None]*direction
            expected = (h @ v) / torch.sqrt(h.square().mean(1)+eps)
            logits = torch.nn.functional.linear(norm(h.float()), w)
            ab = logits.index_select(1, pair)
            delta = ab[:, 0]-ab[:, 1]
            mass = logits.softmax(1).index_select(1, pair).sum(1)
            chunks.append(torch.stack([delta, expected, mass, logits.argmax(1)], dim=1))
        actual, expected, mass, winners = torch.cat(chunks).cpu().numpy().T.reshape(4, *SHAPE)
        if not np.isfinite(actual+mass+expected).all():
            raise FloatingPointError(mode)
        native = np.where(actual >= 0, 1, -1)
        stats[mode] = dict(max_abs_delta_error=float(np.abs(actual-expected).max()),
                           sign_changes=int(((actual >= 0) != (expected >= 0)).sum()),
                           ties=int((actual == 0).sum()), min_abs_margin=float(np.abs(actual).min()))
        results[mode] = dict(forced=native == rows["truth"],
                             exact=winners == ids[(rows["truth"] < 0).astype(int)],
                             top_ab=np.isin(winners, ids), mass=mass,
                             changed=native != rows["action"], native=native, winners=winners.astype(int))
        print(mode, stats[mode], flush=True)
    stats.update(head_sha256=digest, tokens=ids.tolist(), vocab_size=len(w), n_per_mode=int(query.numel()),
                 action_differences=int(results["live"]["changed"].sum()))
    return results, stats


def delay_groups() -> dict[str, np.ndarray]:
    """Position-based masks. Delay is sampled once per sixteen-row evaluation window."""
    assert TEST_LAGS == (2, 6, 10, 14, 18, 22, 26, 30)
    lag = np.repeat(TEST_LAGS, 16)
    return {"all": np.ones_like(lag, bool), "seen": lag <= 10, "novel": lag > 10}


def interval(delta: np.ndarray) -> list[float]:
    """Pair all axes and examples inside each seed, then stratify by target order."""
    if delta.shape[:2] != (len(SEEDS), 2):
        raise ValueError("Expected 32 seeds and 2 directions")
    paired = delta.reshape(len(SEEDS), -1).mean(1)
    rng = np.random.default_rng(6553)
    idx = np.hstack([rng.choice(np.arange(i, len(SEEDS), 2), (10000, len(SEEDS)//2))
                     for i in (0, 1)])
    return [float(paired.mean()), *np.quantile(paired[idx].mean(1), [.025, .975]).tolist()]


def summary(values: dict) -> dict:
    """One cell for each task, prompt family and delay stratum with exact denominators."""
    result = {}
    for band, mask in delay_groups().items():
        group = {}
        for phase, task in enumerate(TASKS):
            group[task] = {}
            for family, name in enumerate(FAMILIES):
                cell = {}
                for field in ("forced", "exact", "mass", "top_ab", "changed"):
                    z = values[field][:, :, phase, family, :][:, :, mask]
                    cell[field] = float(z.mean())
                    if field != "mass":
                        cell[field+"_count"] = int(z.sum())
                    cell["n"] = int(z.size)
                group[task][name] = cell
        result[band] = group
    return result


def pack(values: dict) -> dict:
    """Keep row hashes and the 32x2 counts for paired reanalysis."""
    out = {}
    for field, z in values.items():
        row = dict(sha256=hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest())
        if field in ("forced", "exact", "mass", "changed"):
            row["within_seed_axis_task_family_lag"] = z.reshape(*SHAPE[:-1], 8, 16).sum(-1).tolist()
        out[field] = row
    return out


def archive(rows: dict, results: dict, stats: dict) -> None:
    meta = json.loads(str(rows["meta"]))
    record = reconcile(meta, json.loads(str(rows["hashes"])))
    expected_q = np.array([[p["rule"] for p in r["phases"]] for r in meta]).reshape(*SHAPE[:3])
    q = expected_q[:, :, :, None, None] + 12*np.array(INDEX)[None, None, None, :, None]
    np.testing.assert_array_equal(rows["query"], np.broadcast_to(q, SHAPE))
    np.testing.assert_array_equal(results["live"]["native"], rows["action"])
    if np.max(np.abs(results["clear"]["forced"].reshape(*SHAPE[:-1], 8, 16).sum(-1)-8)) > 0:
        raise RuntimeError("Unbalanced cleared-state window")
    summaries = {k: summary(v) for k, v in results.items()}
    diffs = {}
    for field in ("forced", "exact"):
        live = results["live"][field][:, :, 2].astype(float)
        nobase = results["no_base"][field][:, :, 2].astype(float)
        diffs[field] = {}
        for j, family in enumerate(FAMILIES):
            this = live[:, :, j]
            short, long = this[:, :, :48], this[:, :, 48:]
            diffs[field][family] = {
                "novel_minus_seen": interval(long.mean(-1)-short.mean(-1)),
                "no_base_minus_live": interval(nobase[:, :, j]-this),
                "family_minus_t0": interval(this-live[:, :, 0])}
    record.update(stats=stats, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                  seeds=list(SEEDS), axes=[0, 1], phases=TASKS, families=FAMILIES, lags=TEST_LAGS,
                  shape=SHAPE, query_rules=expected_q.tolist(), summary=summaries,
                  first_paired=diffs, torch=torch.__version__,
                  code_sha256=sha256(Path(__file__)), packed={k: pack(v) for k, v in results.items()})
    (OUT / "relay_native.json").write_text(json.dumps(record, allow_nan=False,
                                                        separators=(",", ":"))+"\n")
    print("Exact replay of", record["exact_endpoint_cells"], "endpoint cells")
    for mode in MODES:
        print(mode, summaries[mode]["all"]["first"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--reuse-collection", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if not args.reuse_collection:
        collect()
    if args.collect_only:
        return
    with np.load(TMP, allow_pickle=False) as data:
        rows = dict(data)
    reconcile(json.loads(str(rows["meta"])), json.loads(str(rows["hashes"])))
    results, stats = score(rows)
    archive(rows, results, stats)


if __name__ == "__main__":
    main()
