"""E44 private coaching. Select the second paid comparison with the target policy."""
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
from experiments.tide43_live import _predictor, inferred_switch
from mqr.studies.crossing42_student import L, R, gain
from mqr.studies.quay44_student import actor

FORMAT = 'quay44-private/1'
POLICY = 'target'
GUIDE = '''每门课私下选一个简称含义，另选黑方或白方。两盘内保持不变，换课可改。
/time 青 仅考虑候选点本身    青代表当前、四手变化或八手变化
/area 紫 退回四手以前       紫代表本点、十字邻点均值或斜邻均值
只把简称后面的公开说明交给本机语言模型。请勿透露私下的答案或身份。
/audit 1 回访第一课，/report 查看记录，/help 查看说明，/q 退出。'''


def fingerprint(weights: dict) -> str:
    """Bind the journal format, selection policy, archive and frozen weights."""
    sources = [Path(__file__), ROOT/'experiments/tide43_live.py',
               ROOT/'experiments/crossing42_scale.py']
    sources += [ROOT/f'mqr/studies/{code}.py' for code in (
        'crossing42_shape', 'tide43_mixture', 'tide43_adjoint', 'tide43_short', 'quay44_student')]
    hashes = [sha256(p.read_bytes()).hexdigest() for p in sources]
    return sha256(packed([FORMAT, POLICY, previous.fingerprint(weights, True), hashes])).hexdigest()


def model_id(student: Profile) -> str:
    """Fingerprint sealed blocks, current evidence, names and inter-lesson weights."""
    active = None
    if student.active is not None:
        active = [student.active, student.count, student.post.tolist(),
                  [c.tolist() for c in student.cards]]
    return sha256(packed([POLICY, student.aliases, student.latest, student.credit.tolist(),
                          [b.tolist() for b in student.blocks], active])).hexdigest()


class Profile:
    """Adapt a real E44 actor to the E42 journal. No independent training implementation."""

    policy = '第二问辨义'

    def __init__(self):
        self.learner = actor(POLICY)
        self.alternative = None

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, 'learner'), name)

    @property
    def shared(self) -> dict:
        """Only the compatibility reporter needs this temporary view."""
        names = list(self.latest)
        if self.active is not None and self.active not in self.latest:
            names.append(self.active)
        return {key: self.distribution(key) for key in names}

    def choose(self, x: np.ndarray, pts: list, review: int | None = None) -> tuple:
        """Record what joint information gain would ask on this same [16,3] menu."""
        self.alternative = None
        if review is None and len(self.cards) == 1:
            k = int(np.argmax(gain(x[R]-x[L], self.post).round(10)))
            self.alternative = [pts[int(L[k])], pts[int(R[k])]]
        return self.learner.choose(x, pts, review)

    def update(self, delta: np.ndarray, answer: int) -> list:
        """Update exactly once. Credit is deferred until the lesson closes."""
        check(len(self.cards) < 4, '教学答复超过四次')
        step = self.learner.update(delta, answer)
        return [*step, self.post.tolist(), model_id(self)]


class Room(previous.Room):
    """Opt-in private journal with one local learner and two frozen board estimators."""

    def __init__(self, path: Path, *, new: bool = False, seed: int = 44071):
        self.path = path.expanduser()
        check(not self.path.resolve().is_relative_to(ROOT), '请将个人记录保存在工程外')
        self.version = None
        self.predictor = _predictor()
        weights = dict(qwen=WEIGHTS, more=self.predictor.fingerprints.copy())
        identity = fingerprint(weights)
        if new:
            self.data = dict(format=FORMAT, contract=identity, weights=weights, policy=POLICY, compact=True,
                             seed=seed, events=[])
        else:
            raw = read_file(self.path)
            saved = json.loads(raw)
            self.data = saved['data']
            check(self.data['format'] == FORMAT and self.data.get('policy') == POLICY
                  and self.data['compact'] is True,
                  '仅接受 E44 个人课堂档案，请另建文件')
            check(self.data['contract'] == identity and self.data['weights'] == weights
                  and saved['sha256'] == sha256(packed(self.data)).hexdigest(),
                  '档案摘要、参数或版本不匹配')
            self.version = sha256(raw).digest()
        self.seed = self.data['seed']
        check(type(self.seed) is int and 0 <= self.seed < 10**8, '种子越界')
        self.student = Profile()
        self.events = self.data['events']
        check(isinstance(self.events, list), '课堂日志无效')
        self.lessons = []
        self.games = 0
        self.ready = False
        if new:
            self.save()

    def _sealed(self, event: dict) -> dict:
        idx = event['end']['index']
        switch = inferred_switch(self.student, idx-1) if idx and not event['review'] else {}
        # Check every signed readout, even for lessons without a positive anchor.
        # The last paid posterior is already in the journal, never fed back into the actor.
        drift = 0.
        for i, old in enumerate(self.lessons):
            last = next(row['step'] for row in reversed(old['rows']) if row['step'] is not None)
            weights = np.asarray(last[3])
            err = self.student.recall(i) - (weights[:3] - weights[3:])
            change = float(np.abs(err).max())
            check(change <= 1.e-10, '已封存课的读出发生变化')
            drift = max(drift, change)
        return dict(credit=self.student.credit.tolist(), model=model_id(self.student),
                    switch=switch, drift=drift)

    def save(self) -> None:
        """Write sealed metadata together with the E42 action journal, atomically."""
        if self.events:
            last = self.events[-1]
            if last['end'] is not None:
                last['mixture'] = self._sealed(last)
        super().save()

    def _answer(self, event: dict, decision: dict, prefix: list[int], delta: np.ndarray,
                ask, show, readonly: bool) -> bool:
        paid = 0 if event['review'] else len(self.student.cards)
        decision.update(credit=self.student.credit.tolist(), before=model_id(self.student),
                        alternative=self.student.alternative, paid_before=paid)
        check((decision['alternative'] is not None) == (decision['buy'] and paid == 1),
              '第二次教学比较错序')

        def prompt(message):
            status = '回访不更新' if event['review'] else f'本课已答 {paid}/4'
            return ask(f'{status}。{message}')

        return super()._answer(event, decision, prefix, delta, prompt, show, readonly)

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
        source = '课初' if self.student.active is not None else ('封存后' if self.lessons else '初始')
        summary = [super().report(), source+'来源权重  ' + '，'.join(
            f'{title} {p:.1%}' for title, p in zip(
                ('最近同名', '更早同名', '重新学习'), self.student.credit, strict=True))]
        second = 0
        changed = 0
        for event in self.lessons:
            for row in event['rows']:
                d = row['decision']
                if d['alternative'] is not None and row['bit'] >= 0:
                    second += 1
                    changed += int(d['alternative'] != d['pair'])
            change = event['mixture']['switch']
            if change:
                words = {True: '变化', False: '相同', None: '未分辨'}
                summary.append(f"第 {event['end']['index']} 课与第 {change['previous']} 课相比，"
                               f"推测含义{words[change['meaning']]}，"
                               f"推测目标方{words[change['orientation']]}。")
        if self.lessons:
            drift = max(ev['mixture']['drift'] for ev in self.lessons)
            summary.append(f'历次封存的读出分量最大绝对偏差 {drift:.2e}。')
        if second:
            summary.append('已封存课中，第二次有效提问与同局面下联合互信息选题不同的有 '
                           f'{changed}/{second} 次。未对其他题索取答复。')
        return '\n'.join(summary)


def main() -> int:
    parser = argparse.ArgumentParser(description='E44 个人指导棋。可在换课时私下改变简称含义和目标方。')
    parser.add_argument('--file', type=Path, required=True, help='工程外的个人档案路径')
    parser.add_argument('--new', action='store_true', help='新建个人档案，不覆盖已有文件')
    parser.add_argument('--report', action='store_true', help='只读重放并显示教学与回访记录')
    parser.add_argument('--seed', type=int, default=44071, help='新建时的棋谱种子')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda', help='仅用于 Qwen')
    args = parser.parse_args()
    try:
        check(not (args.new and args.report), '只读报告不创建新档案')
        room = Room(args.file, new=args.new, seed=args.seed)
        if args.report:
            room.resume(readonly=True)
            print(room.report())
            return 0
        print(GUIDE)
        print('请选择该方当前归属更高或从指定时刻起增量更大的点。回访时请沿用旧课的含义和棋色。')
        print('每课最多四条教学答复。输入 s 跳过，q 暂停。回访只检查已封存的课。')
        if not room.resume():
            return 0
        print(room.report())
        encoder = None
        while True:
            cmd = input('> ').split(maxsplit=2)
            if not cmd:
                continue
            if cmd == ['/q']:
                return 0
            if cmd == ['/help']:
                print(GUIDE)
                continue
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
