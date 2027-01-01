"""E10b. Train a language-directed one-bit write with a real Qwen feedback path."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.bridge_minicpm import EVENT_TEXT, RESULTS, ROOT, sha256, token_pair
from experiments.bridge_prompts import QUESTIONS
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.orbit_arena import draw
from mqr.studies.orbit_loop import ARMS, CUTS, PROBE, PROMPTS, SwitchWriter, Words
from mqr.studies.relay_feedback import Engine

PLAN = ROOT/'analysis/orbit_loop_plan.md'


def data(seed: int) -> tuple:
    """Instruction schedule independent of layouts, terminal orientation panel stratified."""
    rng = np.random.default_rng([seed, 103])
    ids = np.concatenate([rng.permutation(18) for _ in range(3)])
    batches = [(int(i), draw(seed*10000+j, 2*(j % 6))) for j, i in enumerate(ids)]
    panels = {}
    for j in range(500):
        episode = draw(seed*10000+100+j, 30)
        tag = tuple((episode.truth[0, :, 0]*episode.truth[0, :, 1]).tolist())
        panels.setdefault(tag, episode)
        if len(panels) == 8:
            return batches, list(panels.values())
    raise AssertionError('Insufficient orientations')


def bill(ep, i: int, actions: np.ndarray) -> list[bool]:
    turn = ep.fork()
    turn.play(actions)
    turn.reply()
    turn.finish(np.ones(16, dtype=int))
    return turn.feedback(ep.truth[:, i % 6//2, i % 2], np.ones(16, dtype=bool))


def train(words: Words, model: SwitchWriter, mode: str, batches: list) -> tuple:
    model.train()
    opt = torch.optim.Adam([dict(params=[model.when, model.how], lr=.04),
                            dict(params=[model.feedback, model.read], lr=.025),
                            dict(params=[model.cross, model.direct], lr=.065)])
    log = []
    for i, ep in batches:
        rows = torch.tensor(ep.moves, device=words.engine.device)
        opt.zero_grad(set_to_none=True)
        score, slot, bit, pulse = model(words, words.keys[i].expand(len(rows), -1), rows, mode)
        logits = words.engine.answer(score, 11)
        actions = 1-2*logits.detach().argmax(1).cpu().numpy()
        correct = bill(ep, i, actions)
        y = torch.tensor(np.where(correct, actions, -actions) < 0, device=rows.device).long()
        loss = F.cross_entropy(logits, y)
        loss.backward()
        old = torch.cat([p.detach().flatten() for p in model.parameters()])
        trace = dict(i=i, correct=sum(correct), slot=int(slot[0]), loss=float(loss.detach()),
                     feedback_grad=float(model.feedback.grad.norm()), gate_grad=float(model.when.grad.norm()),
                     pulse_grad=float(pulse.grad.norm()), actions=actions.tolist())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        new = torch.cat([p.detach().flatten() for p in model.parameters()])
        trace['step'] = float((new-old).norm())
        log.append(trace)
    if not all(any(t[k] > 0 for t in log) for k in ('feedback_grad', 'gate_grad', 'pulse_grad')):
        raise ArithmeticError('No gradient along a trained path')
    storage = sum(t.numel()*t.element_size() for state in opt.state.values()
                  for t in state.values() if isinstance(t, torch.Tensor))
    return log, storage


@torch.no_grad()
def evaluate(words: Words, model: SwitchWriter, mode: str, panel: list) -> dict:
    model.eval()
    engine = words.engine
    moves = torch.tensor(np.vstack([e.moves for e in panel]), device=engine.device)
    true = np.concatenate([e.truth[:, :, :2] for e in panel]).reshape(len(moves), 6)
    # Two possible messages. Apply the real remaining decoder to each exactly once.
    logits = engine.answer(model.read[0]*model.read.new_tensor([-1., 1.])+model.read[1], 11, full=True)
    if not torch.isfinite(logits).all():
        raise ArithmeticError('Invalid vocabulary')
    pair = logits[:, engine.ab]
    actions = 1-2*pair.argmax(1).cpu().numpy()
    winners = logits.argmax(1).cpu().numpy()
    out = []
    for i in range(len(PROMPTS)):
        q = words.keys[i ^ 1 if mode == 'swap' else i]
        _, slot, bit, _ = model(words, q.expand(len(moves), -1), moves, mode)
        ids = (bit > 0).long().cpu().numpy()
        if not torch.all(bit.abs() == 1) or not (slot == slot[0]).all():
            raise ValueError('Bad instruction or message')
        y = true[:, i % 6]
        full = (winners[ids] == np.asarray(engine.ab)[(y < 0).astype(int)])
        out.append(dict(index=i, selected=int(slot[0]), located=int(slot[0]) == i % 6//2,
                        forced=float(np.mean(actions[ids] == y)), full=float(np.mean(full)),
                        bits=np.packbits(ids).tobytes().hex()))
    result = dict(winners=winners.tolist(), actions=actions.tolist(), items=out)
    for name, group in [('seen', out[:18]), ('held', out[18:]), ('near', out[18:24]), ('far', out[24:])]:
        result[name] = {k: float(np.mean([r[k] for r in group])) for k in ('forced', 'full', 'located')}
    return result


def analyze(rows: list) -> dict:
    draws = np.random.default_rng(10381).integers(len(rows), size=(10000, len(rows)))
    summary = {}
    for mode in ARMS+CUTS:
        summary[mode] = info = {}
        for group in ('seen', 'held', 'near', 'far'):
            info[group] = {}
            for key in ('forced', 'full', 'located'):
                v = np.array([r[mode]['exam'][group][key] for r in rows])
                d = np.array([r['live']['exam'][group][key] for r in rows])-v
                info[group][key] = float(v.mean())
                info[group]['live_minus_'+key] = [float(d.mean()), *np.quantile(
                    d[draws].mean(1), [.025, .975]).tolist()]
        if mode in ARMS:
            info['online'] = float(np.mean([t['correct']/16 for r in rows for t in r[mode]['trace']]))
    return summary


def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start = perf_counter()
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    questions = list(QUESTIONS[:11])+[PROBE]
    _, tokens = token_pair(tokenizer, questions)
    engine = Engine(model, tokenizer, list(EVENT_TEXT), questions, tokens.tolist())
    words = Words(engine, tokenizer)
    rows = []
    for seed in range(10301, 10309):
        batches, panels = data(seed)
        row = dict(seed=seed, train=[ep.moves.tolist() for _, ep in batches],
                   exam=[ep.moves.tolist() for ep in panels])
        for mode in ARMS:
            begin = perf_counter()
            writer = SwitchWriter(words.keys.shape[1], seed).to(engine.device)
            trace, saved = train(words, writer, mode, batches)
            row[mode] = dict(trace=trace, seconds=perf_counter()-begin,
                             exam=evaluate(words, writer, mode, panels), optimizer_bytes=saved)
            if mode == 'live':
                for alt in CUTS:
                    row[alt] = dict(exam=evaluate(words, writer, alt, panels))
            print(seed, mode, int(perf_counter()-start), flush=True)
        rows.append(row)
    if any(p.grad is not None or p.requires_grad for p in model.parameters()):
        raise ArithmeticError('Backbone must be frozen')
    files = [Path(__file__), PLAN, ROOT/'mqr/studies/orbit_loop.py', ROOT/'mqr/studies/relay_feedback.py']
    report = dict(rows=rows, summary=analyze(rows), prompts=PROMPTS, probe=PROBE, ab=engine.ab,
                  hashes={str(p.relative_to(ROOT)): sha256(p) for p in files},
                  parameters=sum(p.numel() for p in writer.parameters()), diagnostics=engine.diagnostics,
                  model_sha256=sha256(DEFAULT_MODEL/'model.safetensors'), seconds=perf_counter()-start,
                  peak=torch.cuda.max_memory_allocated(), version=torch.__version__)
    (RESULTS/'orbit_loop.json').write_text(json.dumps(report, separators=(',', ':'), allow_nan=False))
    print({m: v['held'] for m, v in report['summary'].items()})


if __name__ == '__main__':
    main()
