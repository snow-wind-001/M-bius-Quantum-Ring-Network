"""E34b. Paired Qwen3 intervention experiments on the locked E34 dialogue split."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_minicpm import sha256 as file_digest
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.harbor_real import data, download, check
from mqr.studies.harbor_feedback import Dialogues, decide, fit, predict
from mqr.studies.relay_feedback import Segment, STOP

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/results/harbor_feedback.json"
PLAN = ROOT / "analysis/harbor_feedback_plan.md"
LOCK = "99e29723c864e2cb9d9619fe6cac78516aacce31823b1bce787212dd5e6688ed"


def setup() -> None:
    """Validate pretraining protocol before loading weights."""
    check(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'feedback protocol')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(3403)
    torch.cuda.reset_peak_memory_stats()


class Padded:
    """Replicate each turn independently, clipping left to 40 tokens."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        tokenizer.padding_side = tokenizer.truncation_side = 'left'

    def __call__(self, *args, **kwargs):
        kwargs.update(padding='max_length', max_length=40, truncation=True)
        return self.tokenizer(*args, **kwargs)


@torch.no_grad()
def build(model, tokenizer, texts: list, streams: list) -> tuple:
    """Batch only the four most recent turns per record, never their labels."""
    def line(turn: tuple) -> str:
        return f"{turn[0].title()}: {turn[1]}\nInformation provided:"

    device = model.device
    tok = Padded(tokenizer)
    roles = ('USER', 'ASSISTANT')
    prompts = [line((role, '')) for role in roles]
    who = [0, 1]
    rows = torch.full((len(texts), 4), -1, dtype=torch.long)
    for courses in streams:
        for j in (0, 1, 3):
            for ids in courses[j]:
                for key in ids:
                    turns = texts[key][-4:]
                    check(len(turns) == 4 and rows[key, 0] == -1, 'ID reuse')
                    rows[key] = torch.arange(len(prompts), len(prompts)+4)
                    prompts.extend(map(line, turns))
                    who.extend(roles.index(t[0]) for t in turns)
    blocks = [Segment.build(model.model, tok, prompts[i:i+24], STOP)
              for i in range(0, len(prompts), 24)]
    prefix = {j: tuple(torch.cat([b.prefix[j][i] for b in blocks]) for i in (0, 1))
              for j in blocks[0].prefix}
    part = Segment(*(torch.cat([getattr(b, k) for b in blocks])
                     for k in ('x', 'mask', 'positions')), prefix,
                   torch.cat([b.ref for b in blocks]), STOP)
    del blocks
    keys = torch.arange(len(prompts), device=device)
    clean = torch.cat([part.forward(model.model, idx, torch.zeros_like(part.x[idx]))
                       for idx in keys.split(48)])
    rel = float((clean - part.ref).norm()/part.ref.norm())
    check(rel < 1.e-4, 'prefix cache')
    engine = Dialogues(model.model, part, clean, clean[who], rows.to(device))
    kv = sum(v.numel()*v.element_size() for p in prefix.values() for v in p)
    sizes = tokenizer(prompts, add_special_tokens=True)['input_ids']
    return engine, dict(rows=len(prompts), tokens=int(part.mask.sum()), prefix_bytes=kv,
                        clipped=sum(len(s)>40 for s in sizes), cache_rel=rel,
                        clean_hash=sha256(clean.cpu().numpy().tobytes()).hexdigest())


def audit_path(engine: Dialogues, support: torch.Tensor, theta: torch.Tensor) -> dict:
    """Test the earliest nonzero intervention through both later writes and the final output."""
    out = {}
    for mode in ('live', 'cut'):
        trace = []
        z = engine.features(support, theta.detach().requires_grad_(), mode, trace)
        scalar = z.sum()
        grads = torch.autograd.grad(scalar, trace, allow_unused=True)
        out[mode] = [float(g.norm()) if g is not None else 0. for g in grads]
    check(min(out['live']) > 0 and out['cut'][:2] == [0., 0.] and out['cut'][2] > 0,
          "intervention paths")
    return out


def lesson(streams: list, index: int, device) -> tuple:
    """Keep students independent despite vectorized forward passes."""
    return tuple(torch.as_tensor(np.stack([s[index][i] for s in streams]), device=device)
                 for i in (0, 1))


def student_actions(e: Dialogues, streams: list, paid: torch.Tensor) -> tuple:
    """Forget old heads on the new task. Store a sealed route for old queries."""
    device = paid.device
    init = e.clean.new_zeros(len(streams), e.clean.size(-1)+3)
    old = [lesson(streams, j, device) for j in (0, 1)]
    support, quiz = lesson(streams, 3, device)
    check(all((e.rows[idx] >= 0).all() for pair in old + [(support, quiz)] for idx in pair),
          "uncached utterance")
    gradients = audit_path(e, old[0][0], init)
    actions, updates, times, effects, old_actions = {}, {}, {}, {}, {}
    for mode in ('live', 'cut'):
        frozen = []
        theta = init.clone()
        for j, (a, b) in enumerate(old):
            name = f"source{j}_{mode}"
            theta, updates[name] = fit(e, a, paid[a], theta, mode)
            p, c, _ = predict(e, a, paid[a], b, theta, mode)
            frozen.append((theta.clone(), c.clone(), p.clone()))
            old_actions[name] = p
        for k in (4, 8):
            ids = support[:, :k]
            y = paid[ids]
            check((y >= 0).all(), "no unlabeled support")
            for branch, start in (("transfer", theta), ("reset", init)):
                name = f"{mode}_{branch}_{k}"
                torch.cuda.synchronize()
                begin = perf_counter()
                after, updates[name] = fit(e, ids, y, start, mode)
                torch.cuda.synchronize()
                elapsed = perf_counter() - begin
                p, centre, z = predict(e, ids, y, quiz, after, mode)
                torch.cuda.synchronize()
                times[name] = [elapsed, perf_counter()-begin-elapsed]
                actions[name] = p
                if mode == 'live':
                    alt, _, z_cut = predict(e, ids, y, quiz, after, 'cut')
                    actions[f"same_cut_{branch}_{k}"] = alt
                    actions[f"same_head_cut_{branch}_{k}"] = decide(z_cut, centre)
                    effects[name] = (z-z_cut).norm(dim=-1).mean(-1).tolist()
                    actions[f"no_update_{branch}_{k}"] = predict(e, ids, y, quiz, start, mode)[0]
                    if branch == "transfer":
                        actions[f"mute_{k}"] = predict(e, ids, y, quiz, after, 'mute')[0]
                if branch == "transfer":
                    for j, ((a,b), (saved,c,p0)) in enumerate(zip(old, frozen)):
                        retained = predict(e, a, paid[a], b, saved, mode, c)[0]
                        check(torch.equal(p0, retained), 'old decision drift')
                        old_actions[f"sealed{j}_{mode}_{k}"] = retained
                        old_actions[f"changed{j}_{mode}_{k}"] = predict(e, a, paid[a], b, after, mode, c)[0]
    check(all(torch.isfinite(torch.tensor(v['step_norm'])).all() for v in updates.values()),
          "non-finite update")
    return actions, old_actions, dict(gradient=gradients, updates=updates,
                                      mean_feature_displacement=effects, fit_and_infer_s=times)


def chunk(model, tokenizer, payload: tuple, streams: list) -> tuple:
    """Remove all quiz labels before running all optimization, prediction and protection logic."""
    texts, truth, _, _ = payload
    device = model.device
    e, meta = build(model, tokenizer, texts, streams)
    y = torch.as_tensor(truth, device=device)
    paid = torch.full_like(y, -1)
    for j in (0, 1, 3):
        train, test = lesson(streams, j, device)
        paid[train] = y[train]
        check((paid[test] == -1).all(), 'disjoint exams')
    acts, old, audit = student_actions(e, streams, paid)
    audit['encoding'] = meta
    # Only now open the examination labels. Save no IDs, raw words or embeddings.
    ref = y[lesson(streams, 3, device)[1]]
    scores = {name: (pred == ref).sum(-1).tolist() for name, pred in acts.items()}
    flips = {name: (pred != acts['live_transfer_' + name[-1]]).sum(-1).tolist()
             for name, pred in acts.items()}
    retain = {}
    for name, pred in old.items():
        factor, mode = name.split('_')[:2]
        j = int(factor[-1])
        initial = old[f"source{j}_{mode}"]
        key = y[lesson(streams, j, device)[1]]
        retain[name] = dict(right=(pred == key).sum(-1).tolist(),
                            flips=(pred != initial).sum(-1).tolist())
    audit['prediction_hash'] = sha256(torch.stack(list(acts.values())).cpu().numpy().tobytes()).hexdigest()
    return scores, flips, retain, audit


def paired(scores: dict) -> dict:
    """Predefined 12-student paired bootstrap. Unit = percentage point."""
    rng = np.random.default_rng(3404)
    idx = rng.integers(0, 12, size=(10000, 12))
    result = {}
    for name in ('cut_transfer_4', 'live_reset_4', 'live_reset_8', 'live_transfer_8',
                 'same_cut_transfer_4', 'same_head_cut_transfer_4', 'no_update_transfer_4',
                 'mute_4', 'cut_transfer_8'):
        k = 8 if name == 'cut_transfer_8' else 4
        d = (np.array(scores[f"live_transfer_{k}"]) - scores[name]) * 100/12
        result[f"live_transfer_{k}_minus_{name}"] = [float(d.mean()),
            *np.quantile(d[idx].mean(-1), [.025, .975]).tolist()]
    return result


def assess(model, tokenizer, payload: tuple) -> dict:
    """Compute the full 12-student experiment in three groups to fit 8 GB."""
    _, _, streams, info = payload
    check(len(streams) == 12 and all(not p.requires_grad for p in model.parameters()), 'fixed Qwen')
    begin = perf_counter()
    counts, flips, retain, audits = {}, {}, {}, []
    for i in range(0, 12, 4):
        scores, changed, old, audit = chunk(model, tokenizer, payload, streams[i:i+4])
        for name in scores:
            counts.setdefault(name, []).extend(scores[name])
            flips.setdefault(name, []).extend(changed[name])
        for name, entry in old.items():
            rec = retain.setdefault(name, {'right': [], 'flips': []})
            for key, values in entry.items():
                rec[key].extend(values)
        audits.append(audit)
        print("Finished students", i+4, flush=True)
    elapsed = perf_counter()-begin
    return dict(plan=LOCK, split=info['split'], model=file_digest(DEFAULT_MODEL/'model.safetensors'),
                torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                parameters=sum(p.numel() for p in model.parameters()),
                students=12, old_labels=96, target_labels=[48,96], n_test=144, right=counts,
                sum_right={k:sum(v) for k,v in counts.items()},
                changed_vs_live_transfer=flips, old=retain, paired_pp=paired(counts),
                groups=audits, peak_bytes=torch.cuda.max_memory_allocated(), elapsed_s=elapsed)


def save(result: dict, verify: bool) -> None:
    """Compare all deterministic fields including numerical fingerprints."""
    if verify:
        stored = json.loads(OUT.read_text())
        for row in (stored, result):
            row.pop('elapsed_s')
            row.pop('peak_bytes')
            for g in row['groups']:
                g.pop('fit_and_infer_s')
        check(stored == result, 'deterministic replay')
        print('E34b replay matched')
    else:
        OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def main() -> None:
    """Regenerate using official in-memory data and local weights."""
    args = argparse.ArgumentParser()
    args.add_argument('--verify', action='store_true')
    opt = args.parse_args()
    setup()
    payload = data(download())
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    save(assess(model, tokenizer, payload), opt.verify)


if __name__ == '__main__':
    main()
