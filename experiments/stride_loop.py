"""Train and intervene on an actual Qwen3 event feedback path with skill supervision."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_minicpm import EVENT_TEXT, ROOT, RESULTS, sha256, token_pair
from experiments.bridge_prompts import QUESTIONS
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.orbit_loop import bill, data
from experiments.orbit_query import CACHE, TEXT, deploy, route
from experiments.relay_language import PREFIX, SUFFIX, encode
from experiments.stride_online import inputs, predecessor
from mqr.studies.orbit_loop import PROBE
from mqr.studies.orbit_state import Encoder
from mqr.studies.relay_feedback import Engine
from mqr.studies.relay_student import phase_states
from mqr.studies.stride_loop import ARMS, CUTS, Channel, retain


@torch.no_grad()
def vocabulary(engine: Engine, tokenizer) -> dict:
    """Qwen's actual top token and A/B choice for the only two possible answer pulses."""
    model = engine.model
    text = PREFIX+PROBE.split('10x10 Go. ')[1].split(' Answer A')[0]+SUFFIX
    if token_pair(tokenizer, [text])[1].tolist() != engine.ab:
        raise ArithmeticError('Token pair changed')
    h = torch.tensor(encode(model, tokenizer, [text], engine.device)['question'][0], device=engine.device)
    norm = model.model.norm
    v = (engine.rows[0]-engine.rows[1])*norm.weight
    size = 6*(h.square().mean()+norm.variance_epsilon).sqrt()
    direction = size*v/(v @ v)
    table = model.lm_head(norm(torch.stack([h-direction, h+direction])))
    a = 1-2*table[:, engine.ab].argmax(1).cpu().numpy()
    if a.tolist() != [-1, 1]:
        raise ArithmeticError('Frozen vocabulary cannot render both choices')
    return dict(choices=a.tolist(), top=table.argmax(1).tolist(), question=text, ab=engine.ab)


def learn(engine, model, mode, batch, keys, enc) -> tuple:
    optim = torch.optim.Adam(model.parameters(), lr=.04)
    votes, counts = np.zeros((18, 3, 4)), np.zeros(18, dtype=int)
    trace = []
    for i, ep in batch:
        option = int(route(keys, votes, counts, 'split')[i])
        slot, atom = divmod(option, 4)
        x = enc.encode(ep.moves, (0, 1, 2)).bits
        point = torch.as_tensor(ep.moves[:, 4*slot+3].copy(), device=engine.device)
        signs = torch.as_tensor(x[:, slot], dtype=torch.float32, device=engine.device)
        # Training explicitly pays four possible readouts on the same observed slot.
        probes = torch.arange(4, device=engine.device).repeat(len(point))
        optim.zero_grad(set_to_none=True)
        score, pulse = model(engine, point.repeat_interleave(4), signs.repeat_interleave(4, 0), probes, mode)
        pred = score.view(-1, 4)
        action = retain(pred[:, atom].detach(), ep.moves.shape[1]-4*(slot+1)).cpu().numpy().astype(int)
        verdict = bill(ep, i, action)
        y = np.where(verdict, action, -action)
        votes[i] += np.einsum('n,nij->ij', y, x)
        counts[i] += len(y)
        # Teacher verdicts supervise only routing. Old skills supply internal channel targets.
        loss = (pred-signs).square().mean()
        loss.backward()
        old = torch.cat([p.detach().flatten() for p in model.parameters()])
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        delta = torch.cat([p.detach().flatten() for p in model.parameters()])-old
        trace.append(dict(index=i, option=option, loss=float(loss.detach()), correct=sum(verdict),
                          encoder_grad=float(model.encoder.grad.norm()), pulse_grad=float(pulse.grad.norm()),
                          step=float(delta.norm()), actions=np.packbits(action > 0).tobytes().hex()))
    if not all(any(row[k] > 0 for row in trace) for k in ('encoder_grad', 'pulse_grad', 'step')):
        raise ArithmeticError('No learning through the feedback path')
    cost = sum(v.numel()*v.element_size() for s in optim.state.values() for v in s.values()
               if isinstance(v, torch.Tensor))
    return trace, votes, counts, cost


@torch.no_grad()
def exam(engine, model, mode, panel, choices, enc, vocab) -> dict:
    moves = np.vstack([ep.moves for ep in panel])
    truth = np.concatenate([e.truth[:, :, :2] for e in panel]).reshape(len(moves), 6)
    rows = []
    for i, option in enumerate(choices):
        slot, atom = divmod(int(option), 4)
        # Deploy a single four-turn write, with no access to the other slots.
        part = moves[:, 4*slot:4*(slot+1)]
        state = phase_states(enc.event[np.arange(4) % 2, part], (4,))[4]
        x = enc.book.bits(state)
        if not np.array_equal(x[:, atom], deploy(enc.book, enc.event, moves, option)):
            raise ArithmeticError('Selected gate disagrees')
        point = torch.as_tensor(part[:, -1], device=engine.device)
        inp = torch.as_tensor(x, dtype=torch.float32, device=engine.device)
        q = torch.full_like(point, atom)
        z, _ = model(engine, point, inp, q, mode)
        bit = retain(z, moves.shape[1]-4*(slot+1)).cpu().numpy()
        target = truth[:, i % 6]
        top = np.asarray(vocab['top'])[(bit > 0).astype(int)]
        native = np.asarray(engine.ab)[(target < 0).astype(int)]
        rows.append(dict(choice=int(option), located=int(slot == i % 6//2),
                         message=float(np.mean(bit == x[:, atom])), accuracy=float(np.mean(bit == target)),
                         native=float(np.mean(top == native)), signs=np.packbits(bit > 0).tobytes().hex()))
    return dict(items=rows, **{name:{k:float(np.mean([v[k] for v in group]))
               for k in ('accuracy','message','located','native')}
               for name, group in [('seen', rows[:18]), ('held', rows[18:]), ('near', rows[18:24]),
                                   ('far', rows[24:30]), ('new', rows[30:])]})


def aggregate(rows: list) -> dict:
    draw = np.random.default_rng(12381).integers(len(rows), size=(10000, len(rows)))
    out = {}
    for mode in (*ARMS, *CUTS, 'bag'):
        out[mode] = result = {}
        for group in ('seen','held','near','far','new'):
            result[group] = block = {}
            for key in ('accuracy','message','located','native'):
                a = np.array([r[mode][group][key] for r in rows])
                d = np.array([r['live'][group][key] for r in rows])-a
                block[key] = float(a.mean())
                block['difference_'+key] = [float(d.mean()), *np.quantile(
                    d[draw].mean(1), [.025,.975]).tolist()]
        if mode in ARMS:
            result['online'] = float(np.mean([t['correct']/16 for r in rows for t in r[mode]['trace']]))
    return out


def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    begin = perf_counter()
    base, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    questions = list(QUESTIONS[:11])+[PROBE]
    _, ids = token_pair(tokenizer, questions)
    engine = Engine(base, tokenizer, list(EVENT_TEXT), questions, ids.tolist())
    vocab = vocabulary(engine, tokenizer)
    print(vocab, flush=True)
    event = inputs()[0]
    with np.load(CACHE, allow_pickle=False) as cache:
        if cache['text'].tolist() != TEXT:
            raise ValueError('Old instruction bank changed')
        keys, bag = cache['cue'], cache['bag']
    rows = []
    for seed in range(12301, 12309):
        parent, root = predecessor(seed-3000, event)
        enc = Encoder(parent.source.book, event)
        batch, panel = data(seed)
        rec = dict(seed=seed, root=root)
        for mode in ARMS:
            model = Channel(seed).to(engine.device)
            trace, votes, counts, cost = learn(engine, model, mode, batch, keys, enc)
            choices = route(keys, votes, counts, 'split')
            rec[mode] = exam(engine, model, mode, panel, choices, enc, vocab)
            rec[mode].update(trace=trace, optimizer_bytes=cost)
            if mode == 'live':
                for alt in CUTS:
                    rec[alt] = exam(engine, model, alt, panel, choices, enc, vocab)
                rec['bag'] = exam(engine, model, mode, panel, route(bag, votes, counts, 'split'), enc, vocab)
            elif [r['option'] for r in trace] != [r['option'] for r in rec['live']['trace']]:
                raise ArithmeticError('Different semantic training')
            print(seed, mode, rec[mode]['held'], int(perf_counter()-begin), flush=True)
        rows.append(rec)
    if any(p.grad is not None or p.requires_grad for p in base.parameters()):
        raise ArithmeticError('Frozen backbone changed')
    files = [Path(__file__), ROOT/'mqr/studies/stride_loop.py', ROOT/'analysis/stride_loop_plan.md',
             ROOT/'experiments/orbit_loop.py', ROOT/'experiments/orbit_query.py', CACHE]
    report = dict(rows=rows, summary=aggregate(rows), vocab=vocab, seconds=perf_counter()-begin,
                  parameters=sum(p.numel() for p in model.parameters()), peak=torch.cuda.max_memory_allocated(),
                  sources={str(p.relative_to(ROOT)):sha256(p) for p in files})
    (RESULTS/'stride_loop.json').write_text(json.dumps(report, separators=(',', ':'), allow_nan=False))
    print({k:d['held']['accuracy'] for k,d in report['summary'].items()})


if __name__ == '__main__':
    main()
