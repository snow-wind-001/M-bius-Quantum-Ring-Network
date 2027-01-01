"""E32 local Go preference lessons. Sources score language and play white, only a person grades."""
from __future__ import annotations

import argparse
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np

from experiments import keel_live
from experiments.buoyant_live import Source
from experiments.loom_study import build, menu, prefix, raw
from experiments.loom_shift_encode import FILE, channel, load
from mqr.studies.loom_filter import OrthogonalDelay
from mqr.studies.loom_shift_words import NEW_BOARD, NEW_TIME, SHIFT
from mqr.studies.loom_switch import Tracking
from mqr.studies.loom_words import LAGS
from mqr.studies.tidal_words import ROOT

HOME = ROOT/'.external/loom_sessions'


@lru_cache(maxsize=1)
def whitening() -> np.ndarray:
    return build()[0]


class Live(Source):
    """Use the cached Qwen instrument scores when possible, with local inference for new text."""

    def encode(self, r: int, text: str) -> list:
        if not hasattr(self, 'scores'):
            load()
            with np.load(FILE, allow_pickle=False) as data:
                self.scores = data['x']
                self.neutral = data['neutral']
        if any(text in group for group in (NEW_BOARD, NEW_TIME)[r]):
            return self.scores[SHIFT.index(text)].tolist()
        if self.encoder is None:
            from experiments.loom_encode import Encoder
            self.encoder = Encoder(self.device)
        values = channel(self.encoder, [text], bool(r))[0]
        return (values-self.neutral[r]).tolist()


class Tutor:
    """One evolving model. A private ledger contains every new text encoding and white move."""

    def __init__(self, seed: int):
        self.seed = seed
        self.bank = {}
        self.model = SimpleNamespace()
        self.student = Tracking(self.bank)
        self.fees = {}
        self.games = self.total = 0
        self.last = self.board = None
        self.correctable = False

    def state(self) -> dict:
        learner = self.student
        saved = [dict(words=[w for _, w in k], fee=self.fees[k]) for k in learner.saved]
        return dict(total=self.total, games=self.games, paid=learner.paid, saved=saved,
                    pending=learner.pending is not None, axes=len(learner.axes),
                    weight=learner.weight, last=self.last, correctable=self.correctable,
                    current=[w for _, w in learner.key] if learner.live else None,
                    fee=self.fees.get(learner.key, 0))

    def apply(self, event: dict, live: Live | None = None) -> None:
        s = self.student
        op = event['op']
        self.correctable = False
        if op in ('mark', 'skip'):
            if s.pending is None:
                raise ValueError('当前没有等待点评的行动')
            if op == 'skip':
                s.decline()
                self.last['status'] = '跳过'
            else:
                ok = event['correct']
                self.last['step'] = s.settle(ok)
                self.fees[s.key] = self.fees.get(s.key, 0)+1
                self.last['status'] = '认可' if ok else '改选另一手'
                self.correctable = True
            return
        if s.pending is not None:
            raise ValueError('请先完成点评或跳过')
        if op == 'seal':
            if s.live is None or not s.live[0].n:
                raise ValueError('需要至少一次有效点评才能封存')
            s.seal()
            return
        if op not in ('ask', 'teach', 'test'):
            raise ValueError('无此操作')
        words = event['text']
        if (not isinstance(words, list) or len(words) != 2 or not all(
                isinstance(t, str) and 0 < len(t.strip()) <= 120 for t in words)):
            raise ValueError('请各输入一条描述，每条最多 120 字')
        key = tuple((j, t.strip()) for j, t in enumerate(words))
        if op == 'test':
            if key not in s.saved and (key != s.key or not self.fees.get(key)):
                raise ValueError('请先教过这组原文再盲测')
            s = deepcopy(s)
        elif key in s.saved:
            raise ValueError('已封存的原文可盲测，如需再教请另起新描述')
        elif s.live and s.key != key and s.live[0].n:
            raise ValueError('请先封存当前课，再换新描述')
        entries = event.setdefault('encodings', {})
        for j, text in key:
            # One word may occur in either field. Keep their addresses distinct.
            if (j, text) in self.bank:
                continue
            if live is not None:
                entries[str(j)] = live.encode(j, text)
            values = np.asarray(entries[str(j)], dtype=float)
            if values.shape != (6,) or not np.isfinite(values).all():
                raise ValueError('编码无效')
            self.bank[j, text] = int(values.argmax())
        if self.total % 16 == 0:
            self.rng = random.Random(self.seed+self.games)
            self.board = prefix(self.rng)
            self.memory = OrthogonalDelay()
            for p in self.board.move_history:
                self.memory.push(p)
        points = menu(self.board, self.rng, 2)
        past = self.memory.query(LAGS)
        stones = list(self.board.board)
        diff = raw(self.board, points, past) @ whitening()
        choice, ask, _ = s.propose(key, diff)
        if op == 'teach' and not ask:
            a, x, _, probs = s.pending
            s.pending = a, x, True, probs
            ask = True
        if op == 'test':
            ask = False
        elif not ask:
            s.settle(None)
        point = points[choice]
        self.board.play(point)
        if live is not None:
            event.update(black=point, white=live.reply(self.board.copy()))
        reply = event['white']
        if point != event['black'] or type(reply) is not int or reply not in self.board.legal_moves(include_pass=False):
            raise ValueError('行动记录不一致')
        self.board.play(reply)
        self.memory.push(point)
        self.memory.push(reply)
        self.total += 1
        if self.total % 16 == 0:
            self.board.play(100)
            self.board.play(100)
            self.games += 1
        fields = [self.bank[k] for k in key]
        self.last = dict(words=[w for _, w in key], options=points, move=point, reply=reply, board=stones,
                         channel=fields[0], lag=LAGS[fields[1]], ref=past[fields[1]],
                         status='待点评' if ask else ('盲测' if op == 'test' else '未提问'))


class Journal(keel_live.Archive):
    def __init__(self, path: Path, seed: int, lookup):
        super().__init__(path, seed, lookup)
        if not self.records:
            self.tutor = Tutor(seed)
            self.version = self.pack(self.tutor, [])[:32].hex()

    def replay(self, records: list) -> Tutor:
        t = Tutor(self.seed)
        final = []
        for row in records:
            if row['op'] == 'correct':
                if not final or final[-1]['op'] != 'mark':
                    raise ValueError('只能更正最后一条未继续行动的点评')
                final[-1] = dict(op='mark', correct=not final[-1]['correct'])
            else:
                final.append(row)
        for row in final:
            t.apply(row)
        return t

    def pack(self, tutor, records: list) -> bytes:
        if not isinstance(tutor, Tutor):
            return super().pack(tutor, records)
        data = keel_live.canonical(dict(version=32, seed=self.seed, state=tutor.state(), records=records))
        return sha256(data).digest()+data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='personal')
    p.add_argument('--port', type=int, default=8832)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}', args.name) or not 1024 <= args.port <= 65535:
        raise ValueError('Invalid name or port')
    HOME.mkdir(exist_ok=True, parents=True)
    source = Live(args.device)
    keel_live.HTML = ROOT/'experiments/loom_tutor.html'
    try:
        keel_live.serve(Journal(HOME/(args.name+'.e32'), 32352, source), args.port)
    finally:
        source.close()


if __name__ == '__main__':
    main()
