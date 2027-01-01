"""Read-only role learning after the simple alias-only approach failed on two names."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
import torch

from experiments import shore_edit as base, shore_edit_probe as probe
from mqr.studies.shore_edit import WindowEdit
from mqr.studies.shore_edit_role import endpoints, ridge

PLAN = base.ROOT/'analysis/shore_edit_role_plan.md'
OUT = base.ROOT/'analysis/results/shore_edit_role.json'
TRAIN = (
    ('Return the digit of the {} Go cue from "{}" and "{}".', ('first','second')),
    ('Of these two tags select the {} for the move number. Tags are {} and {}.', ('first','second')),
    ('请给出第{}个围棋代号对应的数字。口令是{}和{}。', ('一','二')),
    ('从以下两个代号中选{}者指代的手数。代号为 {}、{}。', ('前','后')),
)
HOLD = (
    ('Look up the {} of these Go aliases. {} or {}. Answer with its number.', ('first','second')),
    ('Print the move number of the {} cue only. The cues are {} then {}.', ('earlier','later')),
    ('我给两个暗号，查询第{}个的数字。分别是“{}”、“{}”。', ('一','二')),
    ('仅输出{}者对应的地址数字。两个棋谱昵称为 {} 和 {}。', ('前','后')),
)


def pairs(forms: tuple, words: tuple, count: int) -> list:
    return [t.format(r, words[i], words[(i+1)%len(words)])
            for t, roles in forms for i in range(count) for r in roles]


def corpus() -> list:
    train = pairs(TRAIN, base.UNKNOWN, 4)
    for template in ('Give only the Go address for {}.', '围棋代号 {}，请输入位置编号。',
                     'Describe a {} in one sentence.', '请翻译这个单词，{}。'):
        train.extend(template.format(w) for w in base.UNKNOWN)
    old, s = base.questions()
    return (train+pairs(HOLD, base.WORDS, 8)+probe.dual()
            +old[s['blind_en'].start:s['blind_zh'].stop]+old[s['ordinary']])


@torch.no_grad()
def run() -> None:
    old = json.loads(base.OUT.read_text())
    if sha256(base.STORE.read_bytes()).hexdigest() != old['archive']:
        raise ValueError('Bad prior')
    model = base.old.Engine('cuda')
    source = corpus()
    if len(set(source)) != 256:
        raise ValueError('Duplicate prompts')
    _, raw, original = base.old.inputs(model.model, model.tokenizer, source)
    batches = probe.prepare(model, source)
    states = [(model.model.model.embed_tokens(x.input_ids), mask) for x, _, mask, _ in batches]
    bag = torch.cat([(h*mask[:, :, None]).sum(1)/mask.sum(1, keepdim=True) for h, mask in states])
    role = torch.tensor([-1, 1]*16, device='cuda')
    domain = torch.tensor([1]*48+[-1]*16, device='cuda')
    masks = {}
    for name, x in [('context', raw), ('mean', bag)]:
        masks[name] = ridge(x, role)[32:], ridge(x, domain)
    enabled = torch.arange(192, device='cuda') < 160
    target = torch.tensor([0, 1]*48, device='cuda').bool()
    skill = {name: dict(fresh=int((r[:64] == target[:64]).sum()), prior=int((r[64:96] == target[64:]).sum()),
                        allow=int(d[:160].sum()), false_allow=int(d[160:].sum())) for name, (r,d) in masks.items()}
    teachers = json.loads(base.old.PLAY.read_text())['cyclic']
    results = {}
    with np.load(base.STORE, allow_pickle=False) as z:
        right, left = (torch.tensor(z[k], device='cuda') for k in ('right', 'left'))
    for j, seed in enumerate(base.old.SEEDS):
        mapping = teachers[str(seed)]['shared']['drafts'][1]
        editor = WindowEdit(right[j], left, old['gain'])
        arms = {}
        early, late = [torch.cat(parts) for parts in zip(*(endpoints(editor, x, mask)
                                                        for x, mask in states[4:]), strict=True)]
        for name, (sel, scope) in {'first':(torch.zeros_like(enabled), enabled), **masks}.items():
            signal = torch.where(sel[:,None], late, early)
            for policy in (('scope',) if name == 'first' else ('scope','auto')):
                out = editor(raw[64:], signal, enabled if policy == 'scope' else scope)
                pred = model.head(model.norm(out)).argmax(1)
                ids = base.digits(pred.tolist(), model.digits)
                groups = [probe.paired(ids[i:i+16], mapping) for i in range(0,96,16)]
                single = sum(w in mapping and ids[96+i] == mapping[w]
                             for i,w in enumerate(base.WORDS*8))
                arms[name+'_'+policy] = dict(groups=groups, single=single,
                                             flips=int((pred[160:] != original[224:].argmax(1)).sum()))
        results[str(seed)] = arms
    OUT.write_text(json.dumps(dict(rows=results, public=skill, archive=old['archive'],
                                   plan=sha256(PLAN.read_bytes()).hexdigest()), separators=(',', ':'))+'\n')
    print('complete', skill, flush=True)


if __name__ == '__main__':
    run()
