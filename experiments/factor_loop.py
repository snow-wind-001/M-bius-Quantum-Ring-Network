"""E8: causal intervention on the learned event-to-event Qwen3 feedback path."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.bridge_minicpm import EVENT_TEXT, RESULTS, ROOT, sha256, token_pair
from experiments.bridge_prompts import QUESTIONS
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from mqr.studies.factor_loop import (ARMS, CAP, INTERVENTIONS, QUESTION, Dictionary, Writer,
                                      commit, material, target)
from mqr.studies.relay_feedback import Engine

PLAN = ROOT/'analysis/factor_loop_plan.md'
LOCK = '14025ef5927140b3623808f0cdeb4a037caeaf005985543a10f9939faa236fbd'
SEEDS = tuple(range(8301, 8313))
PROBE = 11


def tensor(x: np.ndarray, bank: Dictionary) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.long, device=bank.engine.device)


def step(bank: Dictionary, model: Writer, opt: torch.optim.Optimizer, mode: str,
         rows: np.ndarray) -> dict:
    """One committed window before any correctness evaluations."""
    opt.zero_grad(set_to_none=True)
    score, bits, pulse = model(bank, tensor(rows, bank), mode)
    logits = bank.engine.answer(score, PROBE)
    actions = 1-2*logits.detach().argmax(1).cpu().numpy()
    rewards = commit(rows, actions)
    y = tensor(np.where(rewards, actions, -actions), bank)
    loss = F.cross_entropy(logits, (y < 0).long())
    loss.backward()
    grad = float(model.feedback.grad.norm())
    input_grad = float(pulse.grad.norm())
    before = torch.cat([p.detach().flatten() for p in model.parameters()])
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    return dict(correct=int(rewards.sum()), loss=float(loss.detach()), step=float((after-before).norm()),
                pulse_grad=input_grad, feedback_grad=grad)


@torch.no_grad()
def assess(bank: Dictionary, model: Writer, mode: str, data: np.ndarray) -> dict:
    """Full-vocabulary endpoint after the last step only, with both legal replies."""
    engine = bank.engine
    score, bits, _ = model(bank, tensor(data, bank), mode)
    logits = engine.answer(score, PROBE, full=True)
    pair = logits[:, engine.ab]
    if not torch.isfinite(logits).all() or not (bits.abs() == 1).all():
        raise ArithmeticError('Nonfinite vocabulary or missing bottleneck')
    actions = 1-2*pair.argmax(1).cpu().numpy()
    correct = commit(data, actions)
    winners = logits.argmax(1).cpu().numpy()
    full = winners == np.asarray(engine.ab)[(target(data) < 0).astype(int)]
    codes = bits.cpu().numpy().astype(int)
    seen = {}
    for (_, w), z in zip(data[:, :2], codes):
        seen.setdefault(int(w), []).append(z)
    same = [np.array_equal(v[0], v[1]) for v in seen.values()]
    if mode != 'wide' and not np.array_equal(codes[:, 0], codes[:, 1]):
        raise RuntimeError('Untied one-bit representation')
    if mode in ('blind', 'wide', 'cut', 'constant') and not all(same):
        raise RuntimeError('Unexpected context information in disabled write')
    if mode in ('blind', 'cut', 'constant') and correct.mean() > .75:
        raise RuntimeError('Violation of binary no-feedback upper bound')
    return dict(n=len(data), hits=int(correct.sum()), exact_hits=int(full.sum()),
                forced=float(correct.mean()), exact=float(full.mean()),
                mass=float(logits.softmax(1)[:, engine.ab].sum(1).mean()),
                ab_winners=int(np.isin(winners, engine.ab).sum()),
                ties=int((pair[:, 0] == pair[:, 1]).sum()),
                changed_code=int(len(same)-sum(same)), number_white=len(same),
                actions=actions.tolist(), winners=winners.tolist(), bits=codes.tolist())


def run(bank: Dictionary, seed: int) -> dict:
    batches, test = material(seed)
    training = np.vstack(batches[:8])
    if set(training[:, 1]) & set(test[:, 1]):
        raise RuntimeError('Train/test overlap on White openings')
    out = {}
    for mode in ARMS:
        model = Writer(seed).to(bank.engine.device)
        opt = torch.optim.Adam([dict(params=[model.feedback], lr=.025),
                                dict(params=[model.direct, model.cross], lr=.065),
                                dict(params=[model.read], lr=.025)])
        start = perf_counter()
        trace = [step(bank, model, opt, mode, batch) for batch in batches]
        elapsed = perf_counter()-start
        if not any(r['feedback_grad'] > 0 and r['pulse_grad'] > 0 for r in trace):
            raise ArithmeticError('No gradient through the earlier write')
        result = assess(bank, model, mode, test)
        out[mode] = dict(trace=trace, test=result,
                         train=assess(bank, model, mode, training), train_seconds=elapsed)
        if mode == 'live':
            for alt in INTERVENTIONS:
                res = assess(bank, model, alt, test)
                res['flips'] = int(np.count_nonzero(np.asarray(res['actions']) != result['actions']))
                out[alt] = dict(test=res)
        cost = sum(t.numel()*t.element_size() for state in opt.state.values()
                   for t in state.values() if isinstance(t, torch.Tensor))
    if any(p.requires_grad or p.grad is not None for p in bank.engine.model.parameters()):
        raise ArithmeticError('Unexpected backbone training')
    return dict(seed=seed, stream_sha256=hashlib.sha256(np.stack(batches).tobytes()).hexdigest(),
                test_rows=test.tolist(), train_rows=training.tolist(), arms=out,
                parameters=sum(p.numel() for p in model.parameters()), optimizer_bytes=cost)


def interval(x: np.ndarray) -> list:
    rng = np.random.default_rng(8210)
    draws = rng.choice(x, size=(10000, len(x)), replace=True)
    return [float(x.mean()), *np.quantile(draws.mean(1), [.025, .975]).tolist()]


def summary(rows: list) -> dict:
    table = {}
    for name in ARMS+INTERVENTIONS:
        cases = [r['arms'][name] for r in rows]
        info = {}
        for key in ('forced', 'exact', 'mass'):
            base = np.array([r['arms']['live']['test'][key] for r in rows])
            scores = np.array([r['test'][key] for r in cases])
            info[key] = interval(scores)
            info['live_minus_'+key] = interval(base-scores)
        if name in ARMS:
            info['train'] = float(np.mean([r['train']['forced'] for r in cases]))
            info['online'] = float(np.mean([[v['correct']/16 for v in r['trace']] for r in cases]))
            info['elapsed'] = float(sum(r['train_seconds'] for r in cases))
            info['gradient_median'] = float(np.median([[v['feedback_grad'] for v in r['trace']]
                                                       for r in cases]))
            info['epochs'] = np.array([[v['correct']/16 for v in r['trace']] for r in cases]
                                      ).reshape(-1, 4, 8).mean((0, 2)).tolist()
        else:
            info['flips'] = sum(r['test']['flips'] for r in cases)
        info['changed_code'] = sum(r['test']['changed_code'] for r in cases)
        table[name] = info
    return table


def main() -> None:
    if sha256(PLAN) != LOCK:
        raise RuntimeError('Locked protocol changed')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start = perf_counter()
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    questions = list(QUESTIONS[:PROBE]) + [QUESTION]
    _, tokens = token_pair(tokenizer, questions)
    engine = Engine(model, tokenizer, list(EVENT_TEXT), questions, tokens.tolist())
    bank = Dictionary(engine)
    rows = []
    files = ('experiments/factor_loop.py', 'mqr/studies/factor_loop.py',
             'mqr/studies/relay_feedback.py', 'mqr/studies/bridge_board.py',
             'experiments/bridge_qwen.py', 'experiments/bridge_minicpm.py', 'mqr/go.py')
    sources = {name: sha256(Path(name)) for name in files}
    for seed in SEEDS:
        rows.append(run(bank, seed))
        print('Complete', seed, 'elapsed', round(perf_counter()-start, 1), flush=True)
    if any(sha256(Path(p)) != digest for p, digest in sources.items()):
        raise RuntimeError('Source changed')
    report = dict(seeds=SEEDS, plan_sha256=LOCK, files=sources, question=QUESTION,
                  model_sha256=sha256(DEFAULT_MODEL/'model.safetensors'), rows=rows,
                  summary=summary(rows), cap=CAP, tokens=tokens.tolist(), vocabulary=len(model.lm_head.weight),
                  seconds=perf_counter()-start, diagnostics=engine.diagnostics,
                  peak_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__)
    (RESULTS/'factor_loop.json').write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
