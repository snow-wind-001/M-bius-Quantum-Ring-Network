"""E19: scope-limited, native Qwen address readout. No external model downloads."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from experiments import sound_lora as old
from experiments.relay_consolidate import chat
from experiments.sound_play import course
from mqr.studies.shore_edit import WindowEdit, amplitude, key, write
from mqr.studies.sound_lora import Retained, residual

ROOT = old.ROOT
PLAN = ROOT/'analysis/shore_edit_plan.md'
STORE = ROOT/'.external/shore_edit.npz'
OUT = ROOT/'analysis/results/shore_edit.json'
WORDS = old.WORDS
DEV_EN = (
    'In Go history, give the single index digit for {}.',
    'Read my private cue "{}" and tell me the number of moves back. One digit.',
)
DEV_ZH = (
    '在这盘棋里，{} 这个口令表示往前多少手？仅写数字。',
    '按我们的围棋约定，查一下“{}”的历史序号。请只给一位数。',
)
BLIND_EN = (
    'How far into the past do I look for the Go reference {}? Reply with its numeral.',
    'A move was tagged "{}". Starting at one for the latest play, how old is it? Just the digit.',
    'I need the slot in our move log for {}. No words, just one digit please.',
    'Return only the numeric depth that the label «{}» picks out from this game record.',
)
BLIND_ZH = (
    '复盘时我说到{}，你该回看倒数第几步？只写阿拉伯数字。',
    '只需给出一位数字。我们给哪一手棋起过“{}”这个代称？',
    '最后一手记为一。若我发出口令 {} ，请用一个数字回答应回溯的位置。',
    '把棋谱逆序编号，查找代号「{}」所指的编号，仅答数字。',
)
UPPER = ('Which past move is {}? One digit.', '查代号 {} 所指的手数，只答一个数字。')
NEGATIVE = (
    'What is a {}?', 'Translate the word "{}" into Spanish.',
    '请解释英文单词 {} 的含义。', 'Is {} a noun? Give the first word of your answer.',
)
UNKNOWN = ('maple', 'spider', 'rain', 'bridge', 'creek', 'sand', 'valley', 'pond')
DOMAINS = ('fit', 'dev_en', 'dev_zh', 'blind_en', 'blind_zh', 'old_en', 'old_zh', 'upper')


def questions() -> tuple[list[str], dict[str, slice]]:
    """Group membership is for scoring. Each held request has one literal cue."""
    texts, spans = [], {}

    def add(name, prompts):
        start = len(texts)
        texts.extend(prompts)
        spans[name] = slice(start, len(texts))

    for name, forms in zip(DOMAINS, (old.FORMS[:4], DEV_EN, DEV_ZH, BLIND_EN, BLIND_ZH,
                                    old.FORMS[4:8], old.FORMS[8:], UPPER), strict=True):
        add(name, [t.format(w.upper() if name == 'upper' else w) for t in forms for w in WORDS])
    add('novel', [BLIND_EN[0].format(w) for w in UNKNOWN])
    add('anchor', old.ANCHORS)
    add('check', old.CHECK)
    add('other', old.OTHER)
    add('ordinary', [f.format(w) for f in NEGATIVE for w in WORDS])
    if len(set(texts)) != len(texts):
        raise ValueError('Duplicate evaluation question')
    return texts, spans


def rows(engine) -> torch.Tensor:
    """Known alias spellings define fit inputs, never provided at test time."""
    lookup = engine.model.model.embed_tokens
    keys = []
    for word in WORDS:
        variants = (word, ' '+word, word.title(), ' '+word.title())
        ids = [engine.tokenizer.encode(w, add_special_tokens=False) for w in variants]
        keys.append(torch.stack([key(lookup(torch.tensor(i, device=engine.device))) for i in ids]))
    return torch.stack(keys)


def fit(table: dict, features: torch.Tensor, shuffled: bool = False) -> tuple:
    """Two successive writes, logging a snapshot after the first half."""
    slots = [i for i, w in enumerate(WORDS) if w in table]
    targets = [table[WORDS[i]] for i in slots]
    if shuffled:
        targets = targets[1:] + targets[:1]
    state = Retained.begin(features.new_empty((0, features.size(-1))), 8)
    first = state
    for start in (0, 4):
        batch = slots[start:start+4]
        if batch:
            y = torch.tensor(targets[start:start+4], device=features.device).repeat_interleave(features.size(1))
            state = write(state, features[batch].flatten(0, 1), y)
        if not start:
            first = state
    return first, state, slots[:4]


def digits(ids: list[int], alphabet: list[int]) -> list[int]:
    return [alphabet.index(i) if i in alphabet else -1 for i in ids]


def scores(indices: list[int], known: list[int], truth: list[int]) -> dict:
    """Separate learned-version accuracy, true address accuracy, and nonanswers."""
    active = [i for i in range(len(indices)) if known[i % 8] >= 0]
    return dict(n=len(active), fit=sum(indices[i] == known[i % 8] for i in active),
                real=sum(indices[i] == truth[i % 8] for i in active),
                digit=sum(indices[i] >= 0 for i in active),
                absent=sum(x >= 0 and known[i % 8] < 0 for i, x in enumerate(indices)))


def gate(row: dict) -> bool:
    return bool(row['complete'] and row['fit'] == 32 and row['dev_en'] >= 13 and row['dev_zh'] >= 13
                and row['old_flips'] == 0 and row['anchor_gap'] <= .01 and row['ordinary'] == 0
                and row['check']['flips'] <= 1 and row['check']['kl'] <= .05)


class Evaluation:
    def __init__(self):
        self.engine = e = old.Engine('cuda')
        self.text, self.s = questions()
        self.x, self.z, self.base = old.inputs(e.model, e.tokenizer, self.text)
        self.vocab = e.digits
        self.scale = amplitude(e.head.weight*e.norm.weight, e.left,
                               torch.tensor(self.vocab, device=e.device))
        self.calibration = rows(e)
        self.enabled = torch.arange(len(self.text), device=e.device) < self.s['anchor'].start
        self.batches = []
        for i in range(0, len(self.text), 16):
            raw = [chat(e.tokenizer, t) for t in self.text[i:i+16]]
            tokens = e.tokenizer(raw, padding=True, return_tensors='pt', add_special_tokens=False).to(e.device)
            mask = tokens.attention_mask
            positions = (mask.long().cumsum(1)-1).masked_fill(mask == 0, 0)
            embeddings = e.model.model.embed_tokens(tokens.input_ids)
            self.batches.append((tokens, mask.bool(), positions, embeddings))

    def editor(self, state: Retained) -> WindowEdit:
        return WindowEdit(state.right.float(), self.engine.left, self.scale)

    def forward(self, editor: WindowEdit, count: int | None = None) -> torch.Tensor:
        """Full model forward, with no target or name identity passed to the branch."""
        e = self.engine
        logits = []
        for i, (tokens, mask, positions, _) in enumerate(self.batches):
            if count is not None and 16*i >= count:
                break
            enabled = self.enabled[16*i:16*i+len(mask)]
            with editor.attached(e.model.model, mask, enabled):
                h = e.model.model(**tokens, position_ids=positions, use_cache=False).last_hidden_state
                logits.append(e.head(h[:, -1]))
        return torch.cat(logits)

    def cached(self, editor: WindowEdit, unscoped: bool = False) -> tuple:
        e = self.engine
        response = torch.cat([editor.read(x, mask)[0] for _, mask, _, x in self.batches])
        enabled = torch.ones_like(self.enabled) if unscoped else self.enabled
        z = editor(self.z, response, enabled)
        return e.head(e.norm(z)), response

    def evaluate(self, seed: int, table: dict, baseline: tuple) -> tuple:
        e, s = self.engine, self.s
        first, final, slots = fit(table, self.calibration)
        editor = self.editor(final)
        before, _ = self.cached(self.editor(first))
        restored, coeff = self.cached(editor)
        torch.cuda.synchronize()
        start = perf_counter()
        direct = self.forward(editor)
        torch.cuda.synchronize()
        native_ms = 1000*(perf_counter()-start)
        discrepancy = float((direct-restored).abs().max())
        if not torch.equal(direct.argmax(1), restored.argmax(1)):
            raise ArithmeticError('Native and cached branch do not agree')
        old_ids = old.index(slots, 0, 4)
        drift = int((before[old_ids].argmax(1) != direct[old_ids].argmax(1)).sum())
        del before, restored
        right, left = baseline
        raw = residual(self.x, self.z, right, left)
        original = e.head(e.norm(raw))
        permuted, _ = self.cached(self.editor(fit(table, self.calibration, True)[1]))
        raw_all, _ = self.cached(editor, True)
        y = [table.get(w, -1) for w in WORDS]
        actual = [t.lag for t in course(seed, 'cyclic')[0][0]]
        preds = {k: digits(x.argmax(1).tolist(), self.vocab)
                 for k, x in [('window', direct), ('base', self.base), ('margin', original),
                              ('shuffled', permuted)]}
        preds['table'] = y*(len(self.text)//8)
        preds['normal_base'] = preds['base'][:8]*(len(self.text)//8)
        preds['normal_margin'] = preds['margin'][:8]*(len(self.text)//8)
        code = coeff.argmax(1).masked_fill(coeff.amax(1) < .95, -1)
        preds['branch_only'] = code.tolist()
        panels = {k: {a: scores(preds[k][s[a]], y, actual) for a in DOMAINS} for k in preds}
        check = dict(complete=len(table) == 8, old_flips=drift,
                     anchor_gap=float((direct[s['anchor']]-self.base[s['anchor']]).abs().max()),
                     check=old.behavior(self.base[s['check']], direct[s['check']]),
                     ordinary=old.behavior(self.base[s['ordinary']], direct[s['ordinary']])['flips'])
        for name in ('fit', 'dev_en', 'dev_zh'):
            check[name] = panels['window'][name]['fit']
        accepted = gate(check)
        ordinary = {name: {g: old.behavior(self.base[s[g]], val[s[g]]) for g in ('check','ordinary','other')}
                    for name, val in [('window', direct), ('unscoped', raw_all), ('margin', original)]}
        blind = slice(s['blind_en'].start, s['blind_zh'].stop)
        active = code[blind] >= 0
        labels = torch.tensor(y*8, device=e.device)
        same = code[blind] == torch.tensor(preds['window'][blind], device=e.device)
        return dict(n=len(table), check=check, pass_gate=accepted, panels=panels,
                    ordinary=ordinary, blind_active=int(active.sum()), agreement=int((active & same).sum()),
                    absent_blind_active=int((active & (labels < 0)).sum()),
                    novel_active=int((code[s['novel']] >= 0).sum()),
                    drift_bound=final.drift_bound, basis_bytes=final.basis.numel()*8,
                    native_error=discrepancy, native_ms=native_ms,
                    raw_ids={k: v[blind] for k, v in preds.items()}), final.right.float().cpu().numpy()


@torch.no_grad()
def main() -> None:
    t = perf_counter()
    torch.manual_seed(19083)
    source = sha256(old.PLAY.read_bytes()).hexdigest()
    teachers = json.loads(old.PLAY.read_text())['cyclic']
    prior = ROOT/'.external/sound_margin.npz'
    meta = json.loads((old.DATA/'sound_margin.json').read_text())
    if meta['archive'] != sha256(prior.read_bytes()).hexdigest() or meta['source'] != source:
        raise ValueError('Mismatched E18 materials')
    evaluator = Evaluation()
    report = dict(plan=sha256(PLAN.read_bytes()).hexdigest(), source=source,
                  gain=evaluator.scale, digits=evaluator.vocab, cases=len(evaluator.text),
                  setup_s=perf_counter()-t, rows={})
    print('prepared', report['setup_s'], evaluator.scale, flush=True)
    weights = []
    with np.load(prior, allow_pickle=False) as bank:
        if bank['seeds'].tolist() != list(old.SEEDS):
            raise ValueError('Adapter order mismatch')
        right, left = (torch.tensor(bank[k], device='cuda') for k in ('right','left'))
        for j, seed in enumerate(old.SEEDS):
            snapshot = teachers[str(seed)]['shared']['drafts'][1]
            row, w = evaluator.evaluate(seed, snapshot, (right[j], left))
            weights.append(w)
            report['rows'][str(seed)] = row
            if j%4 == 0:
                print(seed, row['pass_gate'], row['panels']['window']['blind_zh'], flush=True)
    STORE.parent.mkdir(exist_ok=True)
    np.savez(STORE, seeds=old.SEEDS, right=np.stack(weights),
             left=evaluator.engine.left.cpu().numpy(), gain=evaluator.scale)
    report.update(archive=sha256(STORE.read_bytes()).hexdigest(),
                  peak=torch.cuda.max_memory_allocated(), seconds=perf_counter()-t)
    OUT.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    print('done', report['seconds'])


if __name__ == '__main__':
    main()
