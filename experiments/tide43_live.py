"""E43 private classroom with unannounced meaning changes and hidden sides."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from experiments import crossing42_live as previous
from experiments.estuary38_coach import ROOT, check, env, packed, read_file
from experiments.inlet40_words_live import WEIGHTS, local_encoder
from experiments.strait41_live import VALUES, name, parse
from mqr.studies.tide43_mixture import Recall

FORMAT = 'tide43-private/1'


def _predictor():
    import torch
    from experiments.crossing42_predict import Predictor

    torch.set_num_threads(1)
    return Predictor('more', device='cpu')


def fingerprint(weights: dict) -> str:
    """Bind inference, memory, replay and local model identities to this file version."""
    sources = (Path(__file__), ROOT/'mqr/studies/tide43_mixture.py',
               ROOT/'mqr/studies/crossing42_shape.py', ROOT/'experiments/crossing42_scale.py')
    hashes = [sha256(p.read_bytes()).hexdigest() for p in sources]
    return sha256(packed([FORMAT, previous.fingerprint(weights, True), hashes])).hexdigest()


def credit(student: Recall) -> dict:
    """Three source weights and cumulative negative log likelihoods for this lesson."""
    return dict(weights=student.credit.tolist(), losses=student.stream_loss.tolist(),
                loss=float(student.loss))


def model_id(student: Recall) -> str:
    """Check the compact archive, active learner state and all three source weights."""
    active = None
    if student.active is not None:
        active = [student.active, student.count, student.post.tolist(), student.pref.tolist(),
                  [c.tolist() for c in student.cards]]
    return sha256(packed([student.policy, student.mode, student.aliases, student.latest,
                          [b.tolist() for b in student.blocks], credit(student), active])).hexdigest()


def _winner(probs: np.ndarray) -> int | None:
    best = np.flatnonzero(probs.max()-probs < 1.e-10)
    return int(best[0]) if len(best) == 1 else None


def inferred_switch(student: Recall, idx: int) -> dict:
    """Compare two same-name sealed lessons. Return no ground-truth labels."""
    key = student.aliases[idx]
    old = next((i for i in range(idx-1, -1, -1) if student.aliases[i] == key), None)
    if old is None:
        return {}
    a, b = [student.read(i)[:6].reshape(2, 3) for i in (old, idx)]
    result = dict(previous=old+1)
    for axis, label in enumerate(('meaning', 'orientation')):
        l, r = _winner(a.sum(axis)), _winner(b.sum(axis))
        result[label] = None if l is None or r is None else l != r
    return result


class Profile(Recall):
    """The E42 report expects a one-time view of public alias distributions."""

    @property
    def shared(self) -> dict:
        names = list(self.latest)
        if self.active is not None and self.active not in self.latest:
            names.append(self.active)
        return {key: self.distribution(key) for key in names}

    def update(self, delta: np.ndarray, answer: int) -> list:
        """Apply one answer and commit the resulting source weights in the step log."""
        step = super().update(delta, answer)
        return [*step, credit(self), model_id(self)]


class Room(previous.Room):
    """Single local profile. Only user responses update the adaptive mixture."""

    def __init__(self, path: Path, *, new: bool = False, seed: int = 43071):
        self.path = path.expanduser()
        check(not self.path.resolve().is_relative_to(ROOT), '请将个人记录保存在工程外')
        self.version = None
        self.predictor = _predictor()
        weights = dict(qwen=WEIGHTS, more=self.predictor.fingerprints.copy())
        identity = fingerprint(weights)
        if new:
            self.data = dict(format=FORMAT, contract=identity, weights=weights, compact=True,
                             seed=seed, events=[])
        else:
            raw = read_file(self.path)
            saved = json.loads(raw)
            self.data = saved['data']
            check(self.data['format'] == FORMAT and self.data['compact'] is True,
                  '仅接受 E43 个人课堂档案，请另建文件')
            check(self.data['contract'] == identity and self.data['weights'] == weights
                  and saved['sha256'] == sha256(packed(self.data)).hexdigest(),
                  '档案摘要、参数或版本不匹配')
            self.version = sha256(raw).digest()
        self.seed = self.data['seed']
        check(type(self.seed) is int and 0 <= self.seed < 10**8, '种子越界')
        self.student = Profile('bank')
        self.events = self.data['events']
        self.lessons = []
        self.games = 0
        self.ready = False
        if new:
            self.save()

    def _sealed(self, event: dict) -> dict:
        idx = event['end']['index']
        switch = inferred_switch(self.student, idx-1) if idx and not event['review'] else {}
        return dict(credit=credit(self.student), model=model_id(self.student), switch=switch)

    def save(self) -> None:
        """Write sealed metadata together with the E42 action journal, atomically."""
        if self.events:
            last = self.events[-1]
            if last['end'] is not None:
                last['mixture'] = self._sealed(last)
        super().save()

    def _answer(self, event: dict, decision: dict, prefix: list[int], delta: np.ndarray,
                ask, show, readonly: bool) -> bool:
        decision.update(credit=self.student.credit.tolist(), before=model_id(self.student))
        return super()._answer(event, decision, prefix, delta, ask, show, readonly)

    def _run(self, event: dict, ask, show, readonly: bool) -> bool:
        check(('mixture' in event) == (event['end'] is not None), '封存权重记录缺失或错序')
        before = model_id(self.student)
        done = super()._run(event, ask, show, readonly)
        if done:
            if event['review'] or not event['end']['index']:
                check(model_id(self.student) == before, '回访或无答复课改变了记忆')
            check(event['mixture'] == self._sealed(event), '来源权重或解释变化无法复现')
        return done

    def report(self) -> str:
        summary = [super().report(), '跨课来源权重  ' + '，'.join(
            f'{title} {p:.1%}' for title, p in zip(
                ('最近同名', '更早同名', '重新学习'), self.student.credit, strict=True))]
        for event in self.lessons:
            change = event['mixture']['switch']
            if change:
                words = {True: '变化', False: '相同', None: '未分辨'}
                summary.append(f"第 {event['end']['index']} 课与第 {change['previous']} 课相比，"
                               f"推测含义{words[change['meaning']]}，"
                               f"推测目标方{words[change['orientation']]}。")
        return '\n'.join(summary)


def main() -> int:
    parser = argparse.ArgumentParser(description='E43 个人指导棋。可在换课时私下改变简称含义和目标方。')
    parser.add_argument('--file', type=Path, required=True)
    parser.add_argument('--new', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--seed', type=int, default=43071)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda', help='仅用于 Qwen')
    args = parser.parse_args()
    try:
        check(not (args.new and args.report), '只读报告不创建新档案')
        room = Room(args.file, new=args.new, seed=args.seed)
        if args.report:
            room.resume(readonly=True)
            print(room.report())
            return 0
        print('每门课开始前，私下选定简称含义和关注的棋色。两盘内保持不变，换课时可以改变或恢复。')
        print('请选择该方当前归属更高或从指定时刻起增量更大的点。回访时请沿用旧课的含义和棋色。')
        if not room.resume():
            return 0
        print(room.report())
        print('例如 /time 青 只看候选点本身 或 /area 紫 请把棋局倒回四手。不要写出隐含答案。')
        print('/audit 1 回访第一课，/report 查看记录，/q 退出。请使用不含个人信息的简称。')
        encoder = None
        while True:
            cmd = input('> ').split(maxsplit=2)
            if not cmd:
                continue
            if cmd == ['/q']:
                return 0
            if cmd == ['/report']:
                print(room.report())
                continue
            if cmd[0] == '/audit' and len(cmd) == 2 and cmd[1].isdecimal() and len(cmd[1]) <= 6:
                idx = int(cmd[1])
                if not 1 <= idx <= len(room.lessons):
                    print('请输入已封存课号。')
                    continue
                if not room.review(idx):
                    return 0
            elif cmd[0] in ('/time', '/area') and len(cmd) == 3:
                axis = int(cmd[0] == '/area')
                name(axis, cmd[1])
                if encoder is None:
                    encoder = local_encoder(args.device)
                scores = parse(axis, cmd[2], encoder)
                print('学生理解的明示项为', VALUES[1-axis][int(np.argmax(scores))])
                if input('开课请输入 y，其他键取消 > ').strip().lower() != 'y':
                    continue
                if not room.start(axis, cmd[1], scores):
                    return 0
            else:
                print('可用 /time 简称 区域说明、/area 简称 时间说明、/audit 课号、/report 或 /q。')
                continue
            print(room.report())
    except (KeyboardInterrupt, EOFError):
        print('已暂停。重新打开档案可继续。')
    except (OSError, ValueError, TypeError, KeyError, IndexError, AssertionError, RuntimeError) as exc:
        print(f'停止操作。{exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
