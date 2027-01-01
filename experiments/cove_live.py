"""Local E36A paired human classroom. Uses the E35 journal envelope and no past sessions."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from time import perf_counter_ns

import numpy as np

from experiments import pier_live as base
from experiments.cove_shift import teach
from mqr.studies.cove_student import Student
from mqr.studies.cove_shift import Changing
from mqr.studies.cove_query import resolve
from mqr.studies.loom_filter import OrthogonalDelay
from mqr.studies.pier_live import Tutor, identity, room

HOME = room.ROOT / '.external/cove_sessions'
POLICY = 'cove-audit-1'


class Source(base.Live):
    """For new human sessions only, a clear Chinese phrase can correct the frozen address."""

    def encode(self, r: int, text: str) -> list:
        return resolve(r, text, np.asarray(super().encode(r, text))).tolist()


class Pupil:
    """Run a conditional or reset student fed the exact same purchased example."""

    def __init__(self, channels: dict, mode: str):
        self.channels = channels
        self.addresses = {}
        self.memory = Changing(True) if mode == 'audit' else Student(mode)
        self.paid = 0

    def listen(self, key: tuple) -> bool:
        self.belief = self.memory.begin(key, *(self.channels[t] for t in key))
        return True

    def settle(self, label: bool | None) -> float:
        change = self.belief.settle(label)
        self.paid += int(label is not None)
        return change


class Course(Tutor):
    """Keep assignment and evaluation streams separate. The teacher sees only the offered pair."""

    def __init__(self, seed: int, tests: int):
        super().__init__(seed, POLICY, tests, lambda *args: None)
        self.pair = [Pupil(self.channels, mode) for mode in ('audit', 'fresh')]

    def ask(self, e: dict, live) -> None:
        if self.phase != 'train' or self.trained >= 32:
            raise ValueError('当前不在教学阶段')
        game, t = divmod(self.trained, 16)
        nonce = self.seed*1000 + 2*(self.counter-1) + game
        if t == 0:
            self.rng = random.Random(nonce)
            self.board = room.prefix(self.rng)
            self.ring = OrthogonalDelay()
            for p in self.board.move_history:
                self.ring.push(p)
        b = self.board
        self.forbidden.add(b.position_key())
        pair = room.menu(b, self.rng, 2)
        start = perf_counter_ns()
        past = self.ring.query(room.LAGS)
        host, shadow = self.pair[self.controller], self.pair[1-self.controller]
        play, probe = teach(host.memory, host.belief, b, past, pair, nonce*100+t)
        split = perf_counter_ns()
        other, _ = shadow.belief.propose(room.raw(b, pair, past))
        if probe:
            shadow.belief.request(room.raw(b, probe, past))
            self.question = self.context(b, probe)
        end = perf_counter_ns()
        record = dict(board=sha256(bytes(b.move_history)).hexdigest(), actual=pair, probe=probe,
                      black=play, other=pair[int(other)], asked=bool(probe),
                      changed=bool(probe and probe != pair))
        identity(e, 'train', record, live is not None)
        b.play(play)
        if live is not None:
            wait = perf_counter_ns()
            e['white'] = live.reply(b.copy())
            e['white_ns'] = perf_counter_ns() - wait
            e['policy_ns'], e['shadow_ns'] = split-start, end-split
        if type(e['white']) is not int or not 0 <= e['white'] < 100:
            raise ValueError('白方动作无效')
        b.play(e['white'])
        self.ring.push(play)
        self.ring.push(e['white'])
        self.trained += 1
        if t == 15:
            b.play(100)
            b.play(100)
            if not b.game_over or len(b.move_history) != 66:
                raise ValueError('棋局未完成')
            self.games += 1

    def seal(self, e: dict, recording: bool) -> None:
        if self.phase != 'train' or self.trained != 32 or self.games != 2:
            raise ValueError('需要先完成两盘')
        for i, s in enumerate(self.pair):
            if s.paid-self.totals[i] != self.answered or s.belief.n != self.answered:
                raise ValueError('计费与更新不一致')
            s.memory.seal()
            if (self.key in s.memory.index) != bool(self.answered):
                raise ValueError('封存出错')
        identity(e, 'storage', [s.memory.nbytes for s in self.pair], recording)
        self.phase = 'exam'
        self.exam_boards = set()

    def test(self, e: dict, recording: bool) -> None:
        if self.phase != 'exam' or self.issued >= self.tests:
            raise ValueError('请先封存教学或结束本课')
        rng = random.Random(f'blind36/{self.seed}/{self.counter}/{self.issued}')
        for _ in range(100):
            b = room.prefix(rng)
            for _ in range(2*rng.randrange(16)):
                b.play(room.menu(b, rng, 1)[0])
            pos = b.position_key()
            if pos not in self.forbidden and pos not in self.exam_boards:
                self.exam_boards.add(pos)
                break
        else:
            raise ValueError('无法生成新考卷')
        pair = room.menu(b, rng, 2)
        delta = room.raw(b, pair, [b.move_history[-lag] for lag in room.LAGS])
        preds = [int(s.memory.judge(self.key, delta[None])[0]) if self.answered else 0
                 for s in self.pair]
        self.question = self.context(b, pair)
        identity(e, 'exam', dict(board=sha256(bytes(b.move_history)).hexdigest(),
                                 pair=pair, predictions=preds), recording)
        self.issued += 1


class Journal(base.Journal):
    """Preserve the atomic append, correction and offline envelope of the earlier classroom."""

    def __init__(self, path: Path, seed: int | None, lookup, tests: int = 8):
        super().__init__(path, seed, lookup, POLICY, tests, factory=lambda *args: None)
        if not self.records:
            self.tutor = Course(self.seed, tests)
            self.version = self.pack(self.tutor, [])[:32].hex()

    @classmethod
    def offline(cls, path: Path) -> Journal:
        return cls(path, None, None, base.read_image(path)['tests'])

    def replay(self, events: list) -> Course:
        for i, e in enumerate(events):
            if e['id'] != i or (e['op'] == 'correct' and
                                 (not i or e['stream'] != events[i-1]['stream'])):
                raise ValueError('操作编号或更正分区不符')
        tutor = Course(self.seed, self.tests)
        for event in base.effective(events):
            if event['stream'] != ('evaluation' if tutor.phase == 'exam' else 'training'):
                raise ValueError('教学和盲测分区不符')
            tutor.apply(event)
            if tutor.counter != event['course']:
                raise ValueError('课程编号不符')
        return tutor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8836)
    parser.add_argument('--tests', type=int, default=8)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--name', default='trial01')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or not re.fullmatch('[A-Za-z0-9_-]{1,32}', args.name):
        parser.error('端口或匿名档案名有误')
    if HOME.is_symlink():
        parser.error('不使用链接目录')
    path = HOME / (args.name + '.e36')
    if args.report:
        from analysis.pier_live_report import report
        print(json.dumps(report(Journal.offline(path)), indent=2))
        return
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    source = Source(args.device)
    try:
        service = Journal(path, None, source, args.tests)
        base.keel_live.HTML = base.HTML
        base.keel_live.serve(service, args.port)
    finally:
        source.close()


if __name__ == '__main__':
    main()
