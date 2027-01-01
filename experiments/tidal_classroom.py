"""Local E30 dialogue classroom. Every training receipt can be replayed without the model."""
from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np

from experiments import keel_live
from experiments.buoyant_live import Source
from experiments.tidal_expand import observe, Internal
from experiments.tidal_room import boot, pair, prefix
from experiments.tidal_stream import request
from mqr.studies.tidal_arrivals import NEW
from mqr.studies.tidal_guard import Candidate
from mqr.studies.tidal_joint import commit, absorb
from mqr.studies.tidal_semantic import ITEMS
from mqr.studies.tidal_words import ROOT

HOME = ROOT/'.external/tidal_sessions'
CACHE = ITEMS+NEW


class Live(Source):
    """Compute a new private phrase using frozen Qwen, no answer or target labels."""

    def encode(self, text: str) -> list:
        if self.encoder is None:
            self.encoder = Internal(self.device)
        from experiments.tidal_expand import expand
        x, prior = expand({k: v[None] for k, v in observe(self.encoder, text).items()})
        return [x[-1].tolist(), prior[-1].tolist()]


@lru_cache(maxsize=1)
def initial():
    return boot()


class Tutor:
    """Each turn commits only the actual move and the one outcome the teacher supplies."""

    def __init__(self, seed: int, rule: str = 'ledger'):
        self.seed = seed
        self.s = Candidate(initial(), rule)
        self.bank = {w: i for i, w in enumerate(CACHE)}
        self.model = SimpleNamespace()
        self.turn = self.games = self.paid = self.total = self.skipped = 0
        self.last = self.board = self.rng = None
        self.correctable = False
        self.log = []

    def state(self) -> dict:
        s = self.s
        return dict(turn=self.turn, games=self.games, paid=self.paid, total=self.total, skipped=self.skipped,
                    pending=s.pending is not None, correctable=self.correctable, last=self.last,
                    known=len(s.known), maps=sum(i==0 and (k, 1) in s.known for k, i in s.known),
                    rule=s.rule, reviewed=len(s.decisions), adopted=sum(q['step']>1.e-10 for q in s.decisions),
                    unresolved=len(s.buffer), changes=self.log[-6:])

    def register(self, texts: tuple, e: dict, source: Live | None) -> tuple:
        add = e.setdefault('add', {})
        for word in texts:
            if word in self.bank:
                continue
            if source is not None:
                add[word] = source.encode(word)
            x, p = (np.array(t, float) for t in add[word])
            s = self.s
            if (x.shape != s.x.shape[1:] or p.shape!=(4,) or
                    not np.isfinite(p).all() or not abs(np.linalg.norm(x)-1.) < 1.e-8):
                raise ValueError('句子编码不完整')
            if np.any((s.x==x).all(1)):
                raise ValueError('与已有句子编码相同，请调整表述')
            self.bank[word] = len(self.bank)
            s.x = np.vstack((s.x, x))
            s.prior = np.vstack((s.prior, p))
            s.evaluate()
        return tuple(self.bank[word] for word in texts)

    def apply(self, e: dict, source: Live | None = None) -> None:
        op, s = e['op'], self.s
        self.correctable = False
        if op in ('mark', 'skip'):
            if s.pending is None:
                raise ValueError('没有待点评的动作')
            n = len(s.known)
            if op=='mark':
                ok = e.get('correct')
                if type(ok) is not bool:
                    raise ValueError('需要明确给出对或错')
                absorb(s, ok, True)
                self.paid += 1
                self.correctable = True
                self.last['status'] = '已登记正确' if ok else '已登记错误'
                self.log.append(dict(paid=self.paid, correct=ok, cells=len(s.known)-n, waiting=len(s.buffer)))
            else:
                absorb(s, None, True)
                self.skipped += 1
                self.last['status'] = '跳过，未更新'
            return
        if op!='play' or s.pending is not None:
            raise ValueError('请先完成上次点评')
        spec, text = e['signal'], e['text']
        if (not isinstance(spec, list) or len(spec)!=2 or spec[0] not in (0, 1) or type(spec[0]) is not int
                or spec[1] not in ('auto', 'teach', 'blind') or not isinstance(text, str)):
            raise ValueError('请选择初始颜色和教学方式')
        texts = tuple(z.strip() for z in text.splitlines() if z.strip())
        if not 1<=len(texts)<=32 or max(map(len, texts))>120 or len(text)>1800:
            raise ValueError('每次 1–32 条，每条不超过 120 字，合计不超过 1800 字')
        if sum(t not in self.bank for t in set(texts))>8:
            raise ValueError('一次最多引入八个新句子')
        a, mode = spec
        seq = self.register(texts, e, source)
        if self.turn==0 or self.turn==16:
            self.turn = 0
            self.rng = random.Random(self.seed*100+self.games)
            self.board = prefix(self.rng)
        b = self.board
        options, votes, _ = pair(b, self.rng)
        choice, need, path = commit(s, a, seq, votes)
        action = options[choice]
        pre = list(b.board)
        refs = b.move_history[-1:-3:-1]
        uncertain = any(request(s.logits[k]) for k in seq)
        ask = mode=='teach' or (mode=='auto' and need and (len(seq)>1 or uncertain))
        if not ask:
            absorb(s, None, True)
        b.play(action)
        if source is not None:
            e.update(black=action, white=source.reply(b.copy()), ask=ask)
        if (type(e['white']) is not int or e['white'] not in b.legal_moves(include_pass=False)
                or e['black']!=action or e['ask']!=ask):
            raise ValueError('回放与实际对局不符')
        b.play(e['white'])
        self.total += 1
        self.turn += 1
        if self.turn == 16:
            b.play(100)
            b.play(100)
            assert b.game_over
            self.games += 1
        status = ('请点评' if ask else '盲测，未更新' if mode=='blind' else
                  '已有判词可推出结果' if not need else '当前分差较大，未主动提问')
        self.last = dict(text=list(texts), start=a, trace=[j[-1] for j in path], end=int(votes.index(choice)),
                         refs=refs, pair=list(options), chosen=action, reply=e['white'], board=pre,
                         known=not need, status=status, closed=b.game_over)


class Journal(keel_live.Archive):
    def __init__(self, path: Path, seed: int, lookup, rule: str = 'ledger'):
        if rule not in ('ledger', 'guard'):
            raise ValueError('Unknown admission policy')
        self.rule = rule
        super().__init__(path, seed, lookup)
        if not self.records:
            self.tutor = Tutor(self.seed, self.rule)
            self.version = self.pack(self.tutor, [])[:32].hex()

    def replay(self, records: list) -> Tutor:
        final = []
        for row in records:
            if row['op']=='correct':
                if not final or final[-1]['op']!='mark':
                    raise ValueError('仅允许更正上一次点评')
                final[-1] = dict(op='mark', correct=not final[-1]['correct'])
            else:
                final.append(row)
        tutor = Tutor(self.seed, self.rule)
        for row in final:
            tutor.apply(row)
        return tutor

    def pack(self, tutor, records: list) -> bytes:
        if not isinstance(tutor, Tutor):
            return super().pack(tutor, records)
        table = sorted([*k, v] for k, v in tutor.s.known.items())
        body = keel_live.canonical(dict(seed=self.seed, version=30, records=records, known=table,
                                        state=tutor.state(), scores=(tutor.s.scores>0).astype(int).tolist()))
        return sha256(body).digest()+body


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='personal')
    p.add_argument('--port', type=int, default=8830)
    p.add_argument('--rule', choices=('ledger', 'guard'), default='ledger')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}', args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid name or port')
    HOME.mkdir(exist_ok=True, parents=True)
    source = Live(args.device)
    keel_live.HTML = ROOT/'experiments/tidal_tutor.html'
    try:
        keel_live.serve(Journal(HOME/(args.name+'.'+args.rule), 30551, source, args.rule), args.port)
    finally:
        source.close()


if __name__=='__main__':
    main()
