"""Local teaching of compositional Go commands with per-lesson acceptance and replay."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np

from experiments import keel_live
from experiments.buoyant_followup import rotated
from experiments.buoyant_study import Cue, FIELDS, PROGRAMS, ROOT, menu, prefix, teacher_values, verdict
from experiments.fjord_live import Classroom
from mqr.studies.buoyant_guard import Grounded

HOME = ROOT/'.external/buoyant_sessions'


def reference(text: list[str]) -> int | None:
    """Teacher's public rule dictionary. Never called by the student."""
    labels = [next((i for i, group in enumerate(f) if t in group), -1)
              for t, f in zip(text, FIELDS, strict=True)]
    return PROGRAMS.index(tuple(labels)) if -1 not in labels else None


class Source(Classroom):
    def __init__(self, device: str):
        self.device = device
        self.engine = self.encoder = self.reader = None

    def encode(self, r: int, text: str) -> list:
        if self.reader is None:
            from experiments.buoyant_rotate import Reader
            from experiments.shoal_loop_views import ViewEncoder
            self.encoder = ViewEncoder(self.device)
            self.reader = Reader(self.encoder.net, self.encoder.tok)
        return [self.encoder.encode((text,))[0].cpu().tolist(), self.reader.predict(r, text)[0]]


class Tutor:
    """Only an explicit accepted course can replace the official protected memory."""
    def __init__(self, seed: int, arm: str = 'guard'):
        self.seed = seed
        self.school = Grounded(arm)
        # Compatibility hook for the common journal. Keep its vocabulary callback
        # separate from the student and the provisional copy.
        self.model = SimpleNamespace()
        self.trial = None
        self.bank = {}
        self.total = self.paid = self.lesson = self.number = self.turn = self.stage = 0
        self.history = []
        self.text = self.last = self.board = self.mode = None
        self.correctable = False

    def state(self) -> dict:
        s = self.trial
        return dict(total=self.total, paid=self.paid, game=self.number+1, lesson=self.lesson,
                    text=self.text, mode=self.mode, turn=self.turn, stage=self.stage, last=self.last,
                    correctable=self.correctable, pending=bool(s and s.pending is not None),
                    fee=s.n if s else 0, size=s.mask.bit_count() if s else None,
                    width=s.ring.width if s else None, history=self.history,
                    saved=len(self.school.labels), provisional=len(self.school.edges),
                    bytes=self.school.payload(), held=self._complete(),
                    guess=list(PROGRAMS[s.best]) if s else None)

    def _complete(self) -> bool:
        return bool(self.turn == 16 and self.trial and self.trial.pending is None
                    and (self.mode == 'test' or self.stage == 2))

    def _begin(self, event: dict, source: Source | None) -> None:
        texts, mode = event['text'], event['signal']
        if (not isinstance(texts, list) or len(texts) != 3
                or not all(isinstance(t, str) and 0 < len(t.strip()) <= 160 for t in texts)):
            raise ValueError('需要三条指令，每条至多 160 字')
        texts = [t.strip() for t in texts]
        if mode not in ('auto', 'teach', 'test'):
            raise ValueError('请选择学习或盲测')
        if mode == 'auto' and reference(texts) is None:
            raise ValueError('自动判分只支持库中对应字段的短句。自定义短句请选择人工教学。')
        query = []
        for i, t in enumerate(texts):
            if t in rotated() and any(t in g for g in FIELDS[i]):
                cue = rotated()[t]
            else:
                if (i, t) not in self.bank:
                    if source is not None:
                        event.setdefault('keys', {})[str(i)] = source.encode(i, t)
                    v, p = event['keys'][str(i)]
                    self.bank[i, t] = Cue(np.array(v, dtype=float), np.array(p, dtype=float))
                cue = self.bank[i, t]
            query.append(cue)
        self.mode, self.text, self.stage = mode, texts, 1
        self.trial = deepcopy(self.school)
        self.trial.begin(tuple(query))
        self.lesson += 1

    def apply(self, e: dict, source: Source | None = None) -> None:
        op = e['op']
        self.correctable = False
        if op == 'play' and self.trial is None:
            self._begin(e, source)
        s = self.trial
        if s is None:
            raise ValueError('请先开始一课')
        s.semantic = False
        if op == 'play':
            if self.turn >= 16 or s.pending is not None:
                raise ValueError('请先结束本局或回答问题')
            if not self.turn:
                self.rng = random.Random(self.seed*10000 + self.number)
                self.board = prefix(self.rng)
                s.open()
                for point in self.board.move_history:
                    s.push(point)
            b = self.board
            pair = tuple(menu(b, self.rng, 2))
            previous = b.copy()
            choice, ask = s.offer(b.board.copy(), pair)
            ask = bool(ask and self.mode != 'test')
            action = pair[choice]
            b.play(action)
            s.push(action)
            if source is not None:
                e.update(reply=source.reply(b.copy()), action=action, ask=ask)
            if (e['action'] != action or e['ask'] != ask or type(e['reply']) is not int
                    or not 0 <= e['reply'] < 100):
                raise ValueError('历史行动无法复现')
            b.play(e['reply'])
            s.push(e['reply'])
            self.turn += 1
            self.total += 1
            if self.turn == 16:
                b.play(100)
                b.play(100)
            self.last = dict(board=previous.board, pair=list(pair), choice=choice, white=e['reply'],
                             values=[list(teacher_values(previous, p)) for p in pair],
                             refs=[previous.move_history[-k] for k in (1, 2, 16, 32)], mark=None,
                             margin=b.score()['margin_black'] if b.game_over else None)
            if not ask:
                s.settle(None)
            elif self.mode == 'auto':
                # Only after both actual actions. Charge only the requested single bit.
                ok = choice == verdict(previous, pair, reference(self.text))[0]
                if source is not None:
                    e['verdict'] = ok
                if e['verdict'] != ok:
                    raise ValueError('自动判分不一致')
                self._mark(ok)
        elif op in ('mark', 'skip'):
            if s.pending is None or self.mode != 'teach':
                raise ValueError('没有等待中的提问')
            if op == 'skip':
                s.settle(None)
            else:
                self._mark(e['correct'])
                self.correctable = True
        elif op == 'next':
            if self.turn != 16 or self._complete() or s.pending is not None:
                raise ValueError('当前不能换局')
            self.turn, self.stage = 0, 2
            self.number += 1
            self.board = self.last = None
        elif op in ('accept', 'discard'):
            if not self._complete():
                raise ValueError('课程尚未完成')
            save = op == 'accept' and self.mode != 'test'
            if save:
                old = s.count['rejected']
                s.finish()
                if s.rejected or s.count['rejected'] != old:
                    raise ValueError('证据冲突，请放弃本课')
                self.school = s
            self.history.append(dict(lesson=self.lesson, text=self.text, fee=s.n, saved=save,
                                     mode=self.mode, locked=len(self.school.labels),
                                     left=s.mask.bit_count()))
            self.board = self.last = self.trial = self.mode = self.text = None
            self.turn = self.stage = 0
            self.number += 1
        else:
            raise ValueError('未知操作')

    def _mark(self, value: bool) -> None:
        if type(value) is not bool:
            raise ValueError('请提供正误')
        self.trial.settle(value)
        self.last['mark'] = value
        self.paid += 1


class Archive(keel_live.Archive):
    def __init__(self, path: Path, seed: int, lookup):
        super().__init__(path, seed, lookup)
        if not self.records:
            self.tutor = Tutor(seed)
            self.version = self.pack(self.tutor, [])[:32].hex()

    def replay(self, records: list) -> Tutor:
        commands = []
        for j, e in enumerate(records):
            if e['op'] != 'correct':
                commands.append(e)
            elif j and records[j-1]['op'] == 'mark':
                commands[-1] = dict(op='mark', correct=not commands[-1]['correct'])
            else:
                raise ValueError('只允许更正最近一次判词')
        lesson = Tutor(self.seed)
        for e in commands:
            lesson.apply(e)
        if records and records[-1]['op'] == 'correct':
            lesson.correctable = False
        return lesson

    def view(self) -> dict:
        return dict(**super().view(), fields=FIELDS)


def main() -> None:
    opts = argparse.ArgumentParser()
    opts.add_argument('--name', default='personal')
    opts.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    opts.add_argument('--port', type=int, default=8827)
    args = opts.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}', args.name) or not 1024 <= args.port <= 65535:
        raise ValueError('Invalid ledger name or port')
    HOME.mkdir(parents=True, exist_ok=True)
    source = Source(args.device)
    keel_live.HTML = ROOT/'experiments/buoyant_tutor.html'
    try:
        keel_live.serve(Archive(HOME/(args.name+'.dat'), 27901, source), args.port)
    finally:
        source.close()


if __name__ == '__main__':
    main()
