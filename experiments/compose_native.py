"""E7 native full-vocabulary endpoint audit for the four named portable snapshots."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import numerator_vector, sha256
from experiments.bridge_qwen import DEFAULT_MODEL, head_tensors
from experiments.compose_language import REPORT, corpus
from experiments.compose_online import CACHE, ROOT, benchmark, inputs, sample
from mqr.studies.compose_arena import answers
from mqr.studies.compose_checkpoint import dump, load
from mqr.studies.compose_language import FAMILIES
from mqr.studies.compose_student import design, sign

SEEDS = (7501, 7502, 7503, 7504)
FORMS = (0, 3, 4, 5, 6, 7)
RULES = (0, 1, 2, 3, *range(8, 20))
GROUPS = dict(old=RULES[:4], new=RULES[4:], same_axis=RULES[4:8],
              cross_axis=RULES[8:12], conjunction=RULES[12:14], disjunction=RULES[14:])
EVENTS = ROOT / '.external/bridge_qwen.npz'
OUT = ROOT / 'analysis/results/compose_native.json'
SHAPE = (len(SEEDS), len(RULES), len(FORMS), 128)


def reconstruct() -> tuple[dict, list]:
    """Load the published state without updating the student or its gates."""
    event, forms = inputs()
    version = hashlib.sha256(CACHE.read_bytes()+EVENTS.read_bytes()).hexdigest()
    records, rows = [], []
    for seed in SEEDS:
        source = ROOT / f'.external/compose_main_portable_{seed}.json'
        snapshot = ROOT / f'.external/compose_student_{seed}.bin'
        rec, = [r for r in json.loads(source.read_text()) if r['mode'] == 'portable']
        blob = snapshot.read_bytes()
        m = load(blob, version)
        plan, _, _, terminal = sample(seed, 'cross', event)
        if (rec['seed'] != seed or rec['gate'] != m.search.selected or rec['cost'] != m.cost()
                or [r['rule'] for r in rec['lessons']] != [r for r, _ in plan]
                or sorted(r for r, _ in plan) != list(RULES)):
            raise RuntimeError('Checkpoint or schedule mismatch')
        actual = benchmark(m, terminal, forms, plan, tuple(range(8)))
        if actual != rec['end']:
            raise RuntimeError('Endpoint accuracy, balanced accuracy or route mismatch')
        x = design(terminal[1][m.search.selected])
        for rule in RULES:
            truth = answers(terminal[0], rule)
            j = next(k for k, (r, _) in enumerate(plan) if r == rule)
            for f in FORMS:
                q = forms[f][rule]
                score = m.score(x, q)
                action = sign(score)
                if (action == truth).mean() != actual[j][f][0]:
                    raise RuntimeError('Deployed decision differs from logged accuracy')
                rows.append((np.full(len(x), 20*f+rule), truth, action, (score-q.bias)*q.scale))
        if dump(m, version) != blob or snapshot.read_bytes() != blob:
            raise RuntimeError('An endpoint check changed the deployed state')
        records.append(dict(seed=seed, snapshot_sha256=sha256(snapshot), trace_sha256=sha256(source),
                            gate=m.search.selected, primary=m.paid, auxiliary=m.follow_paid,
                            version=version, cells=len(plan)*8))
    return {key: np.asarray(data).reshape(SHAPE) for key, data in
            zip(('query', 'truth', 'action', 'offset'), zip(*rows))}, records


@torch.inference_mode()
def native(rows: dict, batch: int = 256) -> tuple[dict, dict]:
    """Audit both injected residuals and the original question alone via the same native head."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    spec = json.loads(REPORT.read_text())
    if sha256(CACHE) != spec['cache_sha256']:
        raise RuntimeError('Wrong pre-norm feature bank')
    if sha256(DEFAULT_MODEL/'model.safetensors') != spec['model_files']['model.safetensors']:
        raise RuntimeError('Wrong native checkpoint')
    w, g, head_sha = head_tensors(DEFAULT_MODEL, 'cuda')
    with np.load(CACHE, allow_pickle=False) as cached:
        np.testing.assert_array_equal(cached['text'], corpus()[0])
        ids, eps = cached['token_ids'], float(cached['eps'])
        v = numerator_vector(w, g, ids)
        np.testing.assert_array_equal(v.cpu().numpy(), cached['v'])
        h = cached['question'].astype(float)
        np.testing.assert_allclose(h @ cached['v'], cached['scale']*cached['base'],
                                   atol=1e-12, rtol=0)
    if eps != json.loads((DEFAULT_MODEL/'config.json').read_text())['rms_norm_eps']:
        raise RuntimeError('RMSNorm mismatch')
    norm = Qwen3RMSNorm(len(g), eps=eps).to(device=w.device, dtype=w.dtype).eval()
    norm.weight.copy_(g)
    bank = torch.as_tensor(h.reshape(-1, len(g)), device=w.device)
    direction = v/v.dot(v)
    index = torch.as_tensor(rows['query'].ravel(), device=w.device)
    tokens = torch.as_tensor(ids, device=w.device)
    results = {}
    audit = dict(tokens=ids.tolist(), vocab=len(w), head_sha256=head_sha,
                 device=torch.cuda.get_device_name(), torch=torch.__version__,
                 evaluations_per_mode=int(index.numel()))
    for mode in ('portable', 'question_only'):
        delta = torch.as_tensor(rows['offset'].ravel(), device=w.device)
        if mode == 'question_only':
            delta = torch.zeros_like(delta)
        chunks = []
        for left in range(0, len(index), batch):
            sl = slice(left, left+batch)
            y = bank[index[sl]]+delta[sl, None]*direction
            analytic = (y @ v)/torch.sqrt(y.square().mean(1)+eps)
            logits = torch.nn.functional.linear(norm(y.float()), w)
            ab = logits.index_select(1, tokens)
            mass = logits.softmax(1).index_select(1, tokens).sum(1)
            chunks.append(torch.stack([ab[:, 0]-ab[:, 1], analytic, logits.argmax(1), mass], dim=1))
        actual, expected, winners, mass = torch.cat(chunks).cpu().numpy().T.reshape(4, *SHAPE)
        if not np.isfinite(actual+expected+winners+mass).all():
            raise FloatingPointError(mode)
        forced = sign(actual)
        audit[mode] = dict(analytic_flips=int((forced != sign(expected)).sum()),
                           max_abs_error=float(np.abs(actual-expected).max()),
                           min_abs_margin=float(np.abs(actual).min()),
                           ties=int((actual == 0).sum()),
                           forced_sha256=hashlib.sha256(forced.tobytes()).hexdigest(),
                           winners_sha256=hashlib.sha256(winners.astype(np.int64).tobytes()).hexdigest())
        if mode == 'portable':
            audit['logged_action_changes'] = int((forced != rows['action']).sum())
        results[mode] = dict(forced=forced == rows['truth'],
                             exact=winners == ids[(rows['truth'] < 0).astype(int)],
                             top_ab=np.isin(winners, ids), mass=mass)
    return results, audit


def summarize(truth: np.ndarray, measures: dict) -> dict:
    """Compute per-class means inside each seed/task/form before any aggregation."""
    counts = np.stack([(truth == c).sum(-1) for c in (-1, 1)], axis=-1)
    if np.any(counts == 0) or not np.isin(truth, (-1, 1)).all():
        raise ValueError('A positive and negative answer are required in every cell')
    detail = dict(counts=counts.tolist())
    means = {}
    for name, scores in measures.items():
        sums = np.stack([(scores*(truth == c)).sum(-1) for c in (-1, 1)], axis=-1)
        detail[name] = sums.tolist()
        means[name] = (sums/counts).mean(-1)
        if name in ('forced', 'exact'):
            means[name+'_raw'] = scores.mean(-1)
    groups = {}
    for group, rules in GROUPS.items():
        loc = [RULES.index(rule) for rule in rules]
        groups[group] = {FAMILIES[f]: {k: float(v[:, loc, j].mean()) for k, v in means.items()}
                         for j, f in enumerate(FORMS)}
    per_seed = {k: v[:, 4:].mean(1).tolist() for k, v in means.items()}
    return dict(groups=groups, new_per_seed=per_seed, class_sums=detail)


def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    rows, meta = reconstruct()
    values, audit = native(rows)
    sources = ('experiments/compose_native.py', 'experiments/compose_online.py',
               'experiments/compose_portable.py', 'mqr/studies/compose_arena.py',
               'mqr/studies/compose_student.py', 'mqr/studies/compose_checkpoint.py',
               'mqr/studies/compose_portable.py', 'mqr/studies/relay_student.py')
    report = dict(seeds=SEEDS, forms=[FAMILIES[f] for f in FORMS], rules=RULES,
                  groups=GROUPS, classes=[-1, 1], shape=SHAPE, students=meta, audit=audit,
                  hashes={p: sha256(ROOT/p) for p in sources}, cache=sha256(CACHE),
                  events=sha256(EVENTS), language_manifest=sha256(REPORT),
                  summary={k: summarize(rows['truth'], v) for k, v in values.items()})
    OUT.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print(audit)
    for mode in values:
        print(mode, report['summary'][mode]['groups']['new'])


if __name__ == '__main__':
    main()
