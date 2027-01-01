"""Human-only E31 convention lessons on localhost. Never infer or simulate a user's verdict."""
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
from experiments.arc_study import WORDS, features, schedule, prefix, pair
from experiments.tidal_classroom import Live
from mqr.studies.arc_protocol import Reader, Network, PROGRAM, BITS, ACTION, execute
from mqr.studies.arc_noise import Grid
from mqr.studies.tidal_words import ROOT

HOME = ROOT/'.external/arc_sessions'


@lru_cache(maxsize=1)
def base() -> tuple:
    """One completed, paid common-language opening from E31B. No private lessons imported."""
    from experiments.arc_certificate import PATH
    import json
    study = json.loads(PATH.read_bytes())['runs'][0]['0']['cert']
    keys, _ = schedule(31201, 0)
    x, b = features()
    before = b[keys].argmax(1)
    evidence = {}
    for j, k in enumerate(keys):
        bits = 0
        for c in range(2):
            outcome = study['first']['moves'][j*2+c]
            assert outcome[-1] == 1
            predicted = (BITS[before[j]] >> c) & 1
            bits |= (predicted ^ (1-outcome[-2])) << c
        evidence[k] = ACTION[bits]
    assert len(set(evidence.values())) == 4
    return x, b, evidence


class Tutor:
    """A private graph, signed action receipts and append-only common lessons."""

    def __init__(self, seed: int):
        x, b, initial = base()
        self.seed = seed
        self.model = SimpleNamespace()
        self.bank = {s: k for k, s in enumerate(WORDS)}
        self.words = list(WORDS)
        self.known = dict(initial)
        self.reps = {BITS[p]: k for k, p in initial.items()}
        self.x, self.b = x, b
        self.net = Network()
        self.saved = {}
        self.trials = {}
        self.pending = self.last = self.partial = self.board = None
        self.paid = self.total = self.games = 0
        self.correctable = False

    def state(self) -> dict:
        learned = []
        for (a,b), (p, version) in self.saved.items():
            learned.append(dict(a=a, b=b, version=version, fee=self.trials[a,b].steps,
                                rule=[ACTION[PROGRAM[p][x]] for x in BITS]))
        active = [dict(a=a, b=b, left=len(t.keep), hint=t.prior is not None, fee=t.steps)
                  for (a,b),t in self.trials.items() if (a,b) not in self.saved]
        return dict(paid=self.paid, total=self.total, games=self.games, pending=self.pending is not None,
                    saved=learned, active=active, last=self.last, correctable=self.correctable,
                    known=len(self.known), half=self.words[self.partial[0]] if self.partial is not None else None)

    def register(self, texts: list, e: dict, live: Live | None) -> list:
        extra = e.setdefault('extra', {})
        for t in texts:
            if t in self.bank:
                continue
            if live is not None:
                extra[t] = live.encode(t)
            x, b = (np.array(i, float) for i in extra[t])
            if (x.shape != self.x.shape[1:] or b.shape != (4,) or not np.isfinite(b).all()
                    or not np.isfinite(x).all() or abs(np.linalg.norm(x)-1) > 1.e-7):
                raise ValueError('编码无效')
            self.x = np.vstack([self.x,x])
            self.b = np.vstack([self.b,b])
            self.bank[t] = len(self.words)
            self.words.append(t)
        return [self.bank[t] for t in texts]

    def conclude(self, correct: bool) -> None:
        if self.pending is None or type(correct) is not bool:
            raise ValueError('请先出题并明确点评')
        op, edge, key, guess = self.pending
        if op == 'ask':
            trial = self.trials[edge]
            trial.grade(correct)
            if self.net.publish(*edge, trial):
                self.saved[edge] = (trial.best, len(self.known))
        else:
            y = guess ^ int(not correct)
            if self.partial is None:
                self.partial = (key, y)
            else:
                old, white = self.partial
                if old != key:
                    raise ValueError('请完成刚才的句子')
                self.known[key] = ACTION[white + 2*y]
                self.partial = None
        self.paid += 1
        self.correctable = True
        self.pending = None
        self.last['graded'] = correct

    def apply(self, e: dict, live: Live | None = None) -> None:
        op = e['op']
        self.correctable = False
        if op == 'mark':
            self.conclude(e['correct'])
            return
        if self.pending is not None:
            raise ValueError('请先点评上次落子')
        if op not in ('ask', 'teach', 'test'):
            raise ValueError('无此操作')
        signal = e['signal']
        if not isinstance(signal, list) or len(signal)!=3 or any(type(v) is not int for v in signal):
            raise ValueError('选项错误')
        a, b, c = signal
        if not (0 <= a < b < 10 and c in (0,1)):
            raise ValueError('请选择两个不同的教练，按编号从小到大排列')
        edge = (a,b)
        version = len(self.known)
        p = 0
        if op == 'ask':
            if edge in self.saved:
                raise ValueError('这组已经学会，可以用改写句测试')
            if edge not in self.trials:
                self.trials[edge] = Grid(self.net.transport(a,b)[0])
            trial = self.trials[edge]
            q = trial.next_question()
            keys, c, p = [self.reps[q//2]], q%2, trial.best
        else:
            if op == 'test':
                if edge not in self.saved:
                    raise ValueError('请先教完这组约定')
                p, version = self.saved[edge]
            if not isinstance(e['text'], str):
                raise ValueError('请输入句子')
            texts = [t.strip() for t in e['text'].splitlines() if t.strip()]
            if not 1 <= len(texts) <= 16 or max(map(len,texts)) > 120 or len(set(texts)-set(self.bank)) > 6:
                raise ValueError('限 1–16 行、每行最多 120 字、每次至多六个新句')
            if op == 'teach':
                if len(texts)!=1 or self.bank.get(texts[0]) in self.known:
                    raise ValueError('公共教学需要一个尚未教过的句子')
                if self.partial and self.words[self.partial[0]] != texts[0]:
                    raise ValueError('请先完成上一句的第二次教学')
                c = int(self.partial is not None)
            keys = self.register(texts, e, live)
        reader = Reader((self.x, self.b))
        reader.learn(dict(list(self.known.items())[:version]))
        labels = reader.resolve(keys)
        guess = execute(p, labels, c)
        if self.total % 16 == 0:
            self.rng = random.Random(self.seed+self.games)
            self.board = prefix(self.rng)
        board = self.board
        try:
            options, votes, _ = pair(board, self.rng)
        except ArithmeticError:
            # Deterministic enumeration catches rare misses on a sparse choice set.
            from experiments.keel_play import closest
            from itertools import combinations
            options = next((s for s in combinations(board.legal_moves(include_pass=False), 2)
                            if closest(board.move_history,s,0) != closest(board.move_history,s,1)), None)
            if options is None:
                raise ValueError('无可区分的合法点')
            votes = tuple(closest(board.move_history, options, i) for i in (0,1))
        index = trial.commit(q,votes) if op == 'ask' else votes[guess]
        assert index == votes[guess]
        if op != 'test':
            self.pending = (op, edge, keys[0], guess)
        move = options[index]
        stones = board.board.copy()
        refs = board.move_history[-1:-3:-1]
        board.play(move)
        if live is not None:
            e.update(black=move, white=live.reply(board.copy()))
        if move != e['black'] or type(e['white']) is not int or e['white'] not in board.legal_moves(include_pass=False):
            raise ValueError('复盘不符')
        board.play(e['white'])
        self.total += 1
        if self.total % 16 == 0:
            board.play(100)
            board.play(100)
            self.games += 1
        self.last = dict(op=op, a=a, b=b, c=c, end=guess, natural=labels[0] if op=='ask' else None,
                         words=[self.words[k] for k in keys], board=stones, refs=refs, options=list(options),
                         move=move, reply=e['white'], graded=None, version=version)


class Journal(keel_live.Archive):
    """Atomic journal inherited from the local E16 tutor. Only the last grade can be reversed."""

    def __init__(self, path: Path, seed: int, lookup):
        super().__init__(path, seed, lookup)
        if not self.records:
            self.tutor = Tutor(seed)
            self.version = self.pack(self.tutor, [])[:32].hex()

    def replay(self, records: list) -> Tutor:
        tutor = Tutor(self.seed)
        final = []
        for row in records:
            if row['op'] == 'correct':
                if not final or final[-1]['op'] != 'mark':
                    raise ValueError('只能更正刚刚提交的点评')
                final[-1] = dict(op='mark', correct=not final[-1]['correct'])
            else:
                final.append(row)
        for event in final:
            tutor.apply(event)
        return tutor

    def pack(self, tutor, records: list) -> bytes:
        if not isinstance(tutor, Tutor):
            return super().pack(tutor,records)
        data = keel_live.canonical(dict(version=31, seed=self.seed, state=tutor.state(), records=records,
                                         known=list(tutor.known.items())))
        return sha256(data).digest()+data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--name',default='personal')
    p.add_argument('--port',type=int,default=8831)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.name) or not 1024 <= args.port <= 65535:
        raise ValueError('Invalid name or port')
    HOME.mkdir(exist_ok=True,parents=True)
    source = Live(args.device)
    keel_live.HTML = ROOT/'experiments/arc_tutor.html'
    try:
        keel_live.serve(Journal(HOME/(args.name+'.e31'), 31331, source),args.port)
    finally:
        source.close()


if __name__ == '__main__':
    main()
