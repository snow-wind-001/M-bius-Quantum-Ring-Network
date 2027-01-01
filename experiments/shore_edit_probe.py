"""Falsification tests for apparent language transfer after E19 single-name retrieval."""
from __future__ import annotations

from contextlib import nullcontext
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from experiments import shore_edit as main
from experiments.relay_consolidate import chat
from mqr.studies.shore_edit import WindowEdit

WORDS = main.WORDS
PLAN = main.ROOT/'analysis/shore_edit_probe_plan.md'
OUT = main.ROOT/'analysis/results/shore_edit_probe.json'


def dual() -> list[str]:
    """Each consecutive pair changes the requested role while keeping both names."""
    groups = [
        ('Go tags in order: "{}" and "{}". Return the address digit of the {} tag only.',
         ('first', 'second')),
        ('两个围棋代号按顺序为“{}”和“{}”。只输出第{}个代号表示的地址数字。', ('一', '二')),
    ]
    return [fmt.format(a, WORDS[(i+1) % len(WORDS)], role)
            for fmt, roles in groups for i, a in enumerate(WORDS) for role in roles]


def spellings(tokenizer) -> dict:
    variants = {}
    for word in WORDS:
        for alias in (word, ' '+word, word.title(), ' '+word.title()):
            tokens = tuple(tokenizer.encode(alias, add_special_tokens=False))
            if not 1 <= len(tokens) <= 2 or tokens in variants:
                raise ValueError('Expected disjoint one- or two-token spellings')
            variants[tokens] = word
    return variants


def scan(tokens: list[int], dictionary: dict) -> str | None:
    """Read from the same unannotated token windows, refusing multi-name ambiguity."""
    matches = set()
    for i in range(len(tokens)):
        for size in (1, 2):
            span = tuple(tokens[i:i+size])
            if span in dictionary:
                matches.add(dictionary[span])
    return next(iter(matches)) if len(matches) == 1 else None


def paired(pred: list[int], table: dict) -> dict:
    if len(pred) != 16:
        raise ValueError('Expected eight pairs')
    count = changes = joint = answers = 0
    for i, a in enumerate(WORDS):
        b = WORDS[(i+1) % 8]
        if a not in table or b not in table or table[a] == table[b]:
            continue
        x, y = pred[2*i:2*i+2]
        count += 1
        changes += x != y
        joint += x == table[a] and y == table[b]
        answers += (x == table[a])+(y == table[b])
    return dict(pairs=count, switch=changes, joint=joint, correct=answers)


def prepare(model, prompts: list[str]) -> list:
    tok = model.tokenizer
    batches = []
    for i in range(0, len(prompts), 16):
        inputs = tok([chat(tok, p) for p in prompts[i:i+16]], padding=True, return_tensors='pt',
                     add_special_tokens=False).to(model.device)
        mask = inputs.attention_mask
        pos = (mask.long().cumsum(1)-1).masked_fill(mask == 0, 0)
        batches.append((inputs, pos, mask.bool(), torch.ones(len(mask), dtype=torch.bool, device=mask.device)))
    return batches


def execute(model, batches: list, editor=None) -> tuple[list[int], float]:
    """Measure a full native forward after tokenization, including the final vocabulary."""
    answers = []
    torch.cuda.synchronize()
    start = perf_counter()
    for inputs, pos, mask, enabled in batches:
        decoder = model.model.model
        ctx = editor.attached(decoder, mask, enabled) if editor is not None else nullcontext()
        with ctx:
            hidden = decoder(**inputs, position_ids=pos, use_cache=False).last_hidden_state
            answers.append(model.head(hidden[:, -1]).argmax(1))
    torch.cuda.synchronize()
    elapsed = 1000*(perf_counter()-start)
    return main.digits(torch.cat(answers).tolist(), model.digits), elapsed


@torch.no_grad()
def run() -> None:
    frozen = json.loads(main.OUT.read_text())
    teachers = json.loads(main.old.PLAY.read_text())['cyclic']
    if (frozen['source'] != sha256(main.old.PLAY.read_bytes()).hexdigest()
            or frozen['archive'] != sha256(main.STORE.read_bytes()).hexdigest()):
        raise ValueError('Snapshot mismatch')
    model = main.old.Engine('cuda')
    with np.load(main.STORE, allow_pickle=False) as weights:
        if list(weights['seeds']) != list(main.old.SEEDS):
            raise ValueError('Unknown order')
        right, left = [torch.tensor(weights[k], device=model.device) for k in ('right', 'left')]
        scale = float(weights['gain'])
    ref = main.fit(dict(zip(WORDS, range(8))), main.rows(model))[1].right.float()
    dictionary = spellings(model.tokenizer)
    text, spans = main.questions()
    cases = dual()
    recognized = [scan(model.tokenizer.encode(chat(model.tokenizer, s), add_special_tokens=False),
                       dictionary) for s in text+cases]
    dual_batches = prepare(model, cases)
    baseline, _ = execute(model, dual_batches)
    results = {}
    for j, k in enumerate(main.old.SEEDS):
        student = teachers[str(k)]['shared']['drafts'][1]
        editor = WindowEdit(right[j], left, scale)
        pred, _ = execute(model, dual_batches, editor)
        assigned = [student.get(word, -1) for word in WORDS]
        actual = [t.lag for t in main.course(k, 'cyclic')[0][0]]
        estimate = None
        if len(student) == 8:
            cols = torch.tensor(assigned, device=right.device)
            labels = torch.nn.functional.one_hot(cols, 8).float()
            estimate = float((right[j] - labels.T@ref).abs().max())
        match = {}
        for group in ('blind_en', 'blind_zh', 'upper'):
            values = [student.get(w, -1) for w in recognized[spans[group]]]
            match[group] = main.scores(values, assigned, actual)
        rows = {'en': paired(pred[:16], student), 'zh': paired(pred[16:], student),
                'base_en': paired(baseline[:16], student), 'base_zh': paired(baseline[16:], student)}
        results[str(k)] = dict(match=match, paired=rows, raw=pred, reconstruction=estimate)
    single = prepare(model, text[spans['blind_en'].start:spans['blind_zh'].stop])
    timings = []
    for i in range(8):
        arms = (None, editor) if i%2 == 0 else (editor, None)
        values = {}
        for arm in arms:
            ids, latency = execute(model, single, arm)
            name = 'base' if arm is None else 'window'
            if ids != frozen['rows'][str(main.old.SEEDS[-1])]['raw_ids'][name]:
                raise ArithmeticError('Restored outputs differ')
            values[name] = latency
        if i >= 2:
            timings.append(values)
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(), archive=frozen['archive'], rows=results,
               benchmark_ms=timings, recognized_single=sum(w is not None for w in recognized[:len(text)]),
               dual_refusals=recognized[-len(cases):].count(None))
    OUT.write_text(json.dumps(out, separators=(',', ':'), allow_nan=False)+'\n')
    print('complete', len(results), timings, flush=True)


if __name__ == '__main__':
    run()
