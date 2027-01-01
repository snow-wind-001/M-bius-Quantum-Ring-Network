"""E35. Real confirmation transfer with a semantic query, history and differentiable writes."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.bridge_minicpm import sha256 as file_digest
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.pier_real_source import prepare, download, FINGERPRINT
from mqr.studies.pier_real import Questions, START, STOP, Tail, canonical, fit, margin, start

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'analysis/pier_real_plan.md'
RESULT = ROOT / 'analysis/results/pier_real.json'
LOCK = '7a3fc1a05d2148ebfdf4dcf3fb6d4a99c30b2cd8285e7bc68aa73219ae90f6ca'
CONCEPTS = (
    ('movie tickets', 'the cinema location', 'the movie title'),
    ('car repair', 'the repair shop name', 'the reason for service'),
    ('ride booking', 'the pickup address where the ride starts',
     'the destination address where the ride ends'),
)


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError('E35: ' + reason)


def setup() -> None:
    require(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'protocol')
    torch.set_num_threads(1)
    torch.manual_seed(3501)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()


def prompts(row: tuple) -> list:
    """Six prompts independent of label, global turn number and stream assignment."""
    domain, a, b = CONCEPTS[row[0]]
    agent = "Agent: " + row[1].replace("<|", "< |")
    user = "Customer: " + row[2].replace("<|", "< |")
    return [[f"{text}\nFor {domain}, which detail is being confirmed?\n"
             f"A. {x}\nB. {y}\nAnswer only A or B."
             for x, y in ((a,b), (b,a))] for text in (agent, user, agent+'\n'+user)]


@torch.no_grad()
def cache(model, tok, texts: list) -> tuple:
    """Cache independent clean last-token residuals and keys. Keep no source text on disk."""
    tok.padding_side = tok.truncation_side = 'left'
    axis = tok.encode('A', add_special_tokens=False) + tok.encode('B', add_special_tokens=False)
    require(len(axis) == 2, 'single-token alternatives')
    axis = model.lm_head.weight[axis]
    axis = axis[0]-axis[1]
    base = model.model
    x, masks, pos, ref, prefix = [], [], [], [], {}
    tokens, clipped = 0, 0
    template = tok.apply_chat_template([dict(role='user', content='SUBJECT')], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    prompts_in = [template.replace('SUBJECT', s) for s in texts]
    length = 120
    sizes = [len(z) for z in tok(prompts_in, add_special_tokens=False)['input_ids']]
    clipped = sum(s > length for s in sizes)
    for i in range(0, len(texts), 16):
        data = tok(prompts_in[i:i+16], padding='max_length', truncation=True, max_length=length,
                   return_tensors='pt', add_special_tokens=False).to(model.device)
        mask = data.attention_mask
        positions = (mask.cumsum(1)-1).masked_fill(mask == 0, 0)
        out = base(input_ids=data.input_ids, attention_mask=mask, position_ids=positions, use_cache=True,
                   output_hidden_states=True, return_dict=True)
        x.append(out.hidden_states[START][:, -1].contiguous())
        masks.append(mask[:, None, None].bool())
        pos.append(positions[:, -1:])
        ref.append(out.last_hidden_state[:, -1] @ axis)
        for layer in range(START, STOP):
            kv = [v[:, :, :-1] for v in out.past_key_values[layer]]
            if not i:
                prefix[layer] = tuple(v.new_empty(len(texts), *v.shape[1:]) for v in kv)
            for tensor, value in zip(prefix[layer], kv):
                tensor[i:i+len(mask)] = value
        tokens += int(mask.sum())
        del out
    tail = Tail(base, torch.cat(x), torch.cat(masks), torch.cat(pos), prefix, axis)
    kv_bytes = sum(z.numel()*z.element_size() for pair in prefix.values() for z in pair)
    return tail, torch.cat(ref), dict(tokens=tokens, clipped=clipped, prompts=len(texts),
                                       kv_bytes=kv_bytes, template_hash=sha256(template.encode()).hexdigest())


def encode(model, tok, rows: list, streams: list, make_prompts=prompts) -> tuple:
    """Only initialize questions for this independent group of students."""
    indices = np.concatenate([ids for stream in streams for pair in stream for ids in pair])
    questions = {int(i):make_prompts(rows[i]) for i in indices}
    text = sorted({s for item in questions.values() for view in item for s in view})
    mapping = {s:i for i,s in enumerate(text)}
    index = np.zeros((len(rows),3,2), dtype=np.int64)
    for i, items in questions.items():
        index[i] = [[mapping[s] for s in view] for view in items]
    loc = torch.as_tensor(index, device=model.device)
    tail, ref, meta = cache(model, tok, text)
    scores, gradients = [], []
    for ids in torch.arange(len(text), device=model.device).split(32):
        dx = torch.zeros_like(tail.x[ids], requires_grad=True)
        z = tail.forward(ids, dx)
        gs, = torch.autograd.grad(z.sum(), dx)
        scores.append(z.detach())
        gradients.append(gs)
    grad = torch.cat(gradients)
    rate = grad.norm(dim=1)
    raw = torch.cat(scores)
    rel = float((raw-ref).norm()/ref.norm())
    require(rel < 1.e-4 and rate.min() > 0 and torch.isfinite(rate).all(), 'Qwen cache')
    score = canonical(raw[loc])
    batch = Questions(tail, F.normalize(grad, dim=-1), rate,
                      .05*tail.x.norm(dim=-1), loc, score)
    meta.update(rel=rel, min_derivative=float(rate.min()), max_derivative=float(rate.max()),
                digest=sha256(raw.cpu().numpy().tobytes()).hexdigest())
    return batch, meta


def schedule(streams: list, device) -> list:
    """Return index pairs for movie, repair, new target, (matched, shuffled)."""
    return [tuple(torch.as_tensor(np.stack([s[j][t] for s in streams]), device=device)
                  for t in (0,1)) for j in range(4)]


def paths(q: Questions, ids: torch.Tensor) -> dict:
    """Use paid source questions to audit the native logit derivative on the hidden path."""
    out = {}
    for mode in ('live', 'cut'):
        trace = []
        initial = start(len(ids), q.score, mode).requires_grad_()
        raw = margin(q, ids, initial, mode, trace)
        grads = torch.autograd.grad(raw.sum(), trace, allow_unused=True)
        out[mode] = [float(g.norm()) if g is not None else 0. for g in grads]
    require(min(out['live']) > 0. and out['cut'][0] == 0. and out['cut'][1] > 0., 'causal path')
    return out


def play(q: Questions, stages: list, paid: torch.Tensor) -> tuple:
    """All arms pay the same old costs. No exam labels or metrics enter adaptation."""
    teach, quiz = stages[2]
    exam = torch.cat([quiz, *stages[3]], dim=1)
    audit = dict(path=paths(q, stages[0][0]), updates={}, times={})
    scores, old = {}, {}
    infer = torch.no_grad()(margin)
    for mode in ('live', 'cut', 'linear'):
        zero = start(len(teach), q.score, mode)
        theta = zero.clone()
        sealed = []
        for j, (train, test) in enumerate(stages[:2]):
            name = f'{mode}_old_{j}'
            theta, audit['updates'][name] = fit(q, train, paid[train], theta, mode)
            sealed.append(theta.clone())
            old[name] = infer(q, test, theta, mode)
        for role, init in (('transfer',theta), ('cold',zero)):
            label = f'{mode}_{role}'
            curve, counter = [], []
            for k in range(5):
                name = f'{label}_{k}'
                active = init
                if k:
                    torch.cuda.synchronize()
                    t0 = perf_counter()
                    active, audit['updates'][name] = fit(q, teach[:, :k], paid[teach[:, :k]], init, mode)
                    torch.cuda.synchronize()
                    t1 = perf_counter()
                curve.append(infer(q, exam, active, mode))
                if k:
                    torch.cuda.synchronize()
                    audit['times'][name] = [t1-t0, perf_counter()-t1]
                if mode == 'live':
                    counter.append(infer(q, exam, active, 'cut'))
                if role == 'transfer' and k in (2,4):
                    for j, (_, test) in enumerate(stages[:2]):
                        prefix = f'{mode}_old_{j}'
                        before = old[prefix]
                        retained = infer(q, test, sealed[j], mode)
                        require(torch.equal(before, retained), 'sealed outputs')
                        old[f'{prefix}_sealed_{k}'] = retained
                        old[f'{prefix}_latest_{k}'] = infer(q, test, active, mode)
            scores[label] = torch.stack(curve, 1)
            if mode == 'live':
                scores['same_cut_'+role] = torch.stack(counter, 1)
    for name in ('agent', 'user', 'pair', 'mean'):
        r = infer(q, exam, zero, name)
        scores[name] = r[:, None].expand(-1, 5, -1)
    scores['frozen'] = scores['live_transfer'][:, :1].expand(-1,5,-1)
    require(all(torch.isfinite(s).all() for s in scores.values()), 'finite predictions')
    return scores, old, audit


def study_group(model, tok, payload: tuple, first: int) -> dict:
    """Open examination labels only after all choices are finalized."""
    rows, labels, grouped, meta = payload
    streams = grouped[first:first+2]
    q, enc = encode(model, tok, rows, streams)
    stages = schedule(streams, model.device)
    truth = torch.as_tensor(labels, device=model.device)
    paid = torch.full_like(truth, -1)
    for train, _ in stages[:3]:
        paid[train] = truth[train]
    for test in (stages[0][1], stages[1][1], stages[2][1], *stages[-1]):
        require((paid[test] == -1).all(), 'revealed exam feedback')
    scores, retained, audit = play(q, stages, paid)
    counts, flips, effects = {}, {}, {}
    for name, idx, a, b in (('fresh', stages[2][1], 0,6), ('matched',stages[3][0],6,18),
                            ('shuffled',stages[3][1],18,24)):
        pred = {k: (v[..., a:b] < 0).long() for k,v in scores.items()}
        counts[name] = {k:(v == truth[idx][:, None]).sum(-1).tolist() for k,v in pred.items()}
        flips[name] = {k:(v != pred['live_transfer']).sum(-1).tolist() for k,v in pred.items()}
        effects[name] = (scores['live_transfer'][..., a:b] -
                         scores['same_cut_transfer'][..., a:b]).abs().mean(-1).tolist()
    retention = {}
    for name, s in retained.items():
        mode, _, j = name.split('_')[:3]
        before = retained[f'{mode}_old_{j}']
        retention[name] = dict(right=((s < 0) == truth[stages[int(j)][1]]).sum(-1).tolist(),
                               flips=((s < 0) != (before < 0)).sum(-1).tolist(),
                               max_delta=float((s-before).abs().max()))
    score_hash = sha256(torch.stack(list(scores.values())).cpu().numpy().tobytes()).hexdigest()
    return dict(encoding=enc, audit=audit, right=counts, flips=flips, effects=effects,
                retained=retention, score_hash=score_hash)


def summarize(groups: list) -> dict:
    """Bootstrap entire simulated students after all arms have produced their predictions."""
    draws = np.random.default_rng(3503).integers(0,12,size=(10000,12))
    all_results = {}
    for task, n in (('fresh',6), ('matched',12), ('shuffled',6)):
        c = {arm:np.vstack([g['right'][task][arm] for g in groups]) for arm in groups[0]['right'][task]}
        f = {arm:np.vstack([g['flips'][task][arm] for g in groups]) for arm in c}
        def ci(d: np.ndarray) -> list:
            values = 100*d/n
            return [float(values.mean()), *np.quantile(values[draws].mean(1), [.025,.975]).tolist()]
        primary = c['live_transfer'][:,2]
        contrasts = {a:ci(primary-v[:,2]) for a,v in c.items()}
        contrasts['full_cold'] = ci(primary-c['live_cold'][:,4])
        contrasts['full_live'] = ci(primary-c['live_transfer'][:,4])
        contrasts['full_linear'] = ci(primary-c['linear_cold'][:,4])
        gate = contrasts['live_cold'][1] > 0 and min(contrasts[x][1] for x in ('full_cold','full_live')) >= -5.
        hit = {a:(v >= .8*n) for a,v in c.items()}
        matched = (~hit['live_transfer'][:,0]) & (~hit['live_cold'][:,0])
        status = {a:dict(current=m.sum(0).tolist(), ever=np.maximum.accumulate(m,1).sum(0).tolist(),
                         from_below=np.maximum.accumulate(m[matched],1).sum(0).tolist())
                  for a,m in hit.items()}
        all_results[task] = dict(n=12*n, totals={a:v.sum(0).tolist() for a,v in c.items()},
                                 flips={a:v.sum(0).tolist() for a,v in f.items()}, test_gate=bool(gate),
                                 contrasts=contrasts, threshold=status, common_below=int(matched.sum()))
    return all_results


def assess(model, tok, payload: tuple) -> dict:
    """Limit the GPU to two students per group and keep only summary logs on host."""
    require(not any(p.requires_grad for p in model.parameters()), 'frozen model')
    t0 = perf_counter()
    groups = []
    for i in range(0,12,2):
        groups.append(study_group(model, tok, payload, i))
        print('Finished', i+2, 'elapsed seconds', round(perf_counter()-t0, 2), flush=True)
    elapsed = perf_counter()-t0
    summary = summarize(groups)
    return dict(plan=LOCK, data=FINGERPRINT, license='CC BY 4.0', source=payload[-1],
                model=file_digest(DEFAULT_MODEL/'model.safetensors'), torch=str(torch.__version__),
                parameters=sum(p.numel() for p in model.parameters()), device=torch.cuda.get_device_name(),
                groups=groups, summary=summary, peak=torch.cuda.max_memory_allocated(), elapsed_s=elapsed)


def save(report: dict, verify: bool) -> None:
    if verify:
        from analysis.pier_real_replay import compare
        previous = json.loads(RESULT.read_text())
        print('E35 counts verified, numerical audit', compare(previous, report), flush=True)
    else:
        RESULT.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument('--verify', action='store_true')
    opt = args.parse_args()
    setup()
    data = prepare(download())
    model, tok = load_frozen(DEFAULT_MODEL, 'cuda')
    save(assess(model,tok,data), opt.verify)


if __name__ == '__main__':
    main()
