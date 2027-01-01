"""E45 personal classroom. Keep explicit-language corrections and Go preferences separate."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Callable

import numpy as np

from experiments import crossing42_live as previous, quay44_live as legacy
from experiments.estuary38_coach import ROOT, check, env, packed, read_file
from experiments.inlet40_words_live import WEIGHTS, local_encoder
from experiments.strait41_live import VALUES, name
from experiments.tide43_live import _predictor, inferred_switch
from mqr.studies.crossing42_student import L, R, gain
from mqr.studies.inlet40_words import Reader, turns, views
from mqr.studies.soundings45_student import actor

FORMAT = 'soundings45-private/1'
POLICY = 'memory'
GUIDE = '''两盘内保持简称和私下选择的棋色不变。换课可以改义。
/time 青 仅考虑候选点本身    青代表当前、四手变化或八手变化
/area 紫 退回四手以前       紫代表本点、十字邻点均值或斜邻均值
/teach-time 退回四手以前     独立教一句时间说明，用 1、2 或 3 纠正
/teach-area 只评价中心点     独立教一句区域说明，用 1、2 或 3 纠正
只把公开说明交给本机语言模型。请勿透露私下答案或身份。
/audit 1 回访第一课，/report 查看记录，/help 查看说明，/q 退出。'''


def fingerprint(weights: dict) -> str:
    """Bind both online learners, action acquisition and journal format to the weights."""
    files = [Path(__file__), Path(legacy.__file__)]
    files += [ROOT/f'mqr/studies/{k}.py' for k in ('soundings45_student','inlet40_words','sound39_text')]
    hashes = [sha256(p.read_bytes()).hexdigest() for p in files]
    return sha256(packed([FORMAT, POLICY, legacy.fingerprint(weights), hashes])).hexdigest()


def model_id(student: Profile) -> str:
    """Fingerprint sealed blocks and current evidence without exposing private rules."""
    return sha256(packed([POLICY, legacy.model_id(student)])).hexdigest()


def reader_id(reader: Reader) -> str:
    """Digest the complete semantic state between prompts."""
    check(reader.pending is None and not reader.queue, '语义答复尚未结算')
    return sha256(packed([reader.w.tolist(), reader.h.tolist(), reader.b.tolist(),
                          reader.count, [[z.tolist(),m.tolist()] for z,m in reader.anchors]])).hexdigest()


def semantic(axis: int, clause: str, encoder: Callable, *, verify: bool = False) -> np.ndarray:
    """Produce one explicit-axis [3,13] matrix from the public clause alone."""
    word = clause.strip()
    check(type(axis) is int and axis in (0, 1) and 0 < len(word) <= 256, '请提供 1 至 256 字的公开说明')
    pieces = turns(word)
    check(len(pieces) <= 24, '每条公开说明最多 24 句')
    scores = {s:encoder(s) for s in dict.fromkeys([word,*pieces])}
    x, _, _ = views(word, scores)
    if verify:
        direct, _, _ = views(word, scores, direct=True)
        np.testing.assert_array_equal(x, direct)
    return x[axis]


class Profile(legacy.Profile):
    """Use the very same acquisition rule as the independent E45 main study."""

    policy = '行动收益'

    def __init__(self):
        self.learner = actor(POLICY)
        self.alternative = None

    def choose(self, x: np.ndarray, pts: list, review: int | None = None) -> tuple:
        """Record the mutual-information choice on this same menu without buying its label."""
        selection = self.learner.choose(x, pts, review)
        self.alternative = None
        if selection[2]:
            k = int(np.argmax(gain(x[R]-x[L], self.post).round(10)))
            self.alternative = [pts[int(L[k])], pts[int(R[k])]]
        return selection

    def update(self, delta: np.ndarray, answer: int) -> list:
        check(len(self.cards) < 4, '本课教学答复已满')
        step = self.learner.update(delta, answer)
        return [*step, self.post.tolist(), model_id(self)]


class Room(previous.Room):
    """A joint stream of paid public-clause lessons and two-game shorthand lessons."""

    def __init__(self, path: Path, *, new: bool = False, seed: int = 45071):
        self.path = path.expanduser()
        check(not self.path.resolve().is_relative_to(ROOT), '请将个人记录保存在工程外')
        self.version = None
        self.predictor = _predictor()
        weights = dict(qwen=WEIGHTS, more=self.predictor.fingerprints.copy())
        identity = fingerprint(weights)
        if new:
            self.data = dict(format=FORMAT, contract=identity, weights=weights, policy=POLICY,
                             compact=True, seed=seed, events=[])
        else:
            raw = read_file(self.path)
            saved = json.loads(raw)
            self.data = saved['data']
            check(self.data['format'] == FORMAT and self.data.get('policy') == POLICY
                  and self.data['compact'] is True, '仅接受 E45 个人课堂档案，请另建文件')
            check(self.data['contract'] == identity and self.data['weights'] == weights
                  and saved['sha256'] == sha256(packed(self.data)).hexdigest(),
                  '档案摘要、参数或版本不匹配')
            self.version = sha256(raw).digest()
        self.seed = self.data['seed']
        check(type(self.seed) is int and 0 <= self.seed < 10**8, '种子越界')
        self.student = Profile()
        self.reader = Reader()
        self.events = self.data['events']
        check(isinstance(self.events, list), '课堂日志无效')
        self.lessons = []
        self.games = 0
        self.ready = False
        if new:
            self.save()

    def scores(self, features: np.ndarray) -> list[float]:
        """Predict prior to accepting a language or board response."""
        x = np.asarray(features, float)
        check(x.shape == (3,13) and np.isfinite(x).all(), '语义特征无效')
        y = x @ self.reader.w
        check(np.isfinite(y).all(), '语义输出无效')
        return y.tolist()

    def teach(self, axis: int, features: np.ndarray, ask=input, show=print) -> bool:
        """Only an explicit three-way correction can train the semantic reader."""
        check(type(axis) is int and axis in (0, 1), '请选择语义维度')
        pred = int(np.argmax(self.scores(features)))
        event = dict(kind='teach', axis=axis, x=features.tolist(), prior=reader_id(self.reader),
                     prediction=pred, reply=None)
        return self._add(event, ask, show)

    def start(self, axis: int, label: str, features: np.ndarray, ask=input, show=print) -> bool:
        """The hidden axis is complementary to the one used to create features."""
        name(axis, label)
        scores = self.scores(features)
        event = dict(kind='board', axis=axis, label=label, x=features.tolist(),
                     prior=reader_id(self.reader), scores=scores, explicit=int(np.argmax(scores)), review=0)
        return self._add(event, ask, show)

    def review(self, lesson: int, ask=input, show=print) -> bool:
        """Replay the old interpretation even if the language reader has since changed."""
        check(type(lesson) is int and 1 <= lesson <= len(self.lessons), '请使用已封存课号')
        old = self.lessons[lesson-1]
        event = dict(kind='board', review=lesson, prior=reader_id(self.reader),
                     **{key:old[key] for key in ('axis','label','scores','explicit','x')})
        return self._add(event, ask, show)

    def _tutorial(self, event: dict, ask, show, readonly: bool) -> bool:
        axis, pred = event['axis'], event['prediction']
        check(type(axis) is int and axis in (0,1) and not event['rows'] and 'mixture' not in event,
              '语义教学记录无效')
        check(pred == int(np.argmax(self.scores(event['x']))), '语义预答不符')
        bit = event['reply']
        pending = bit is None
        if pending:
            check(event['end'] is None, '语义教学记录缺失')
            if readonly:
                return False
            choices = VALUES[axis]
            show(f'学生先判断为{choices[pred]}。' + '，'.join(f'{j+1} = {s}' for j,s in enumerate(choices)))
            while True:
                reply = ask('教正确含义 1 / 2 / 3，s 跳过，q 暂停 > ').strip().lower()
                if reply == 'q':
                    return False
                if reply in ('1','2','3','s'):
                    bit = -1 if reply == 's' else int(reply)-1
                    break
        check(type(bit) is int and -1 <= bit <= 2, '语义标签错误')
        step = None
        if bit >= 0:
            result = self.reader.decide(np.array(event['x'], float), True)
            check(result == (pred,True), '语义预答次序错误')
            step = self.reader.pay(bit)
            self.reader.seal()
        summary = dict(step=step, reader=reader_id(self.reader), archive=model_id(self.student))
        if pending:
            event.update(reply=bit, end=summary)
            self.save()
            if step:
                show(f"已收到三选一答复，读出变动 {step['step']:.4f}。")
        else:
            check(event['end'] == summary, '语义更新无法复现')
        return True

    def _sealed(self, event: dict) -> dict:
        idx = event['end']['index']
        switch = inferred_switch(self.student, idx-1) if idx and not event['review'] else {}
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
        if self.events:
            last = self.events[-1]
            if last['kind'] == 'board' and last['end'] is not None:
                last['mixture'] = self._sealed(last)
        super().save()

    def _answer(self, event: dict, decision: dict, prefix: list[int], delta: np.ndarray,
                ask, show, readonly: bool) -> bool:
        paid = 0 if event['review'] else len(self.student.cards)
        decision.update(credit=self.student.credit.tolist(), before=model_id(self.student),
                        alternative=self.student.alternative, paid_before=paid)
        check((decision['alternative'] is not None) == decision['buy'], '选题记录次序错误')

        def prompt(message):
            status = '回访不更新' if event['review'] else f'本课已答 {paid}/4'
            return ask(f'{status}。{message}')

        return super()._answer(event, decision, prefix, delta, prompt, show, readonly)

    def _run(self, event: dict, ask, show, readonly: bool) -> bool:
        before = model_id(self.student)
        check(event['prior'] == reader_id(self.reader), '语言状态无法复现')
        if event['kind'] == 'teach':
            done = self._tutorial(event, ask, show, readonly)
            check(model_id(self.student) == before, '语义纠错改变了棋局记忆')
            return done
        check(event['kind'] == 'board' and ('mixture' in event) == (event['end'] is not None),
              '封存记录缺失或错序')
        if event['review']:
            j = event['review']
            check(type(j) is int and 1 <= j <= len(self.lessons)
                  and event['x'] == self.lessons[j-1]['x'], '回访语义记录改变')
        else:
            check(self.scores(event['x']) == event['scores'], '明示项无法复现')
        done = super()._run(event, ask, show, readonly)
        check(event['prior'] == reader_id(self.reader), '棋局更新改变了语言读出')
        if done:
            if event['review'] or not event['end']['index']:
                check(model_id(self.student) == before, '回访或无答复课改变了记忆')
            check(event['mixture'] == self._sealed(event), '来源权重或解释变化无法复现')
        return done

    def report(self) -> str:
        summary = [f'已封存 {len(self.lessons)} 课，完成 {self.games} 盘，记忆块 {len(self.student.blocks)}。']
        before = paid = changed = review = 0
        for event in self.events:
            if event['kind'] == 'teach':
                before += int(event['reply'] == event['prediction'])
                continue
            rows = [r for r in event['rows'] if r['bit'] is not None and r['bit'] >= 0]
            correct = sum(r['decision']['action'] == r['bit'] for r in rows)
            skipped = sum(r['bit'] == -1 for r in event['rows'])
            end = event['end']
            title = '未完成' if not end else ('回访' if event['review'] else '教学')+str(end['index'] or '未封存')
            summary.append(f"{title} {name(event['axis'],event['label'])} ／ "
                           f"{VALUES[1-event['axis']][event['explicit']]}，"
                           f"答复前命中 {correct}/{len(rows)}，跳过 {skipped}。")
            if event['review']:
                review += len(rows)
            else:
                paid += len(rows)
                changed += sum(r['decision']['alternative'] != r['decision']['pair'] for r in rows)
        summary.append(f'明示项三选一教学 {self.reader.count} 条，答复前命中 {before} 条。'
                       f'语义学习数组 {self.reader.payload} 字节，棋局学习数组 {self.student.memory()} 字节。')
        summary.append(f'收到教学 {paid} 位，回访 {review} 位。同菜单下与联合互信息选题不同 {changed}/{paid} 次。')
        summary.append('来源权重  ' + '，'.join(f'{title} {p:.1%}' for title,p in zip(
            ('最近同名','更早同名','重新学习'), self.student.credit, strict=True)))
        for event in self.lessons:
            change = event['mixture']['switch']
            if change:
                words = {True:'变化',False:'相同',None:'未分辨'}
                summary.append(f"第 {event['end']['index']} 课与第 {change['previous']} 课相比，"
                               f"推测含义{words[change['meaning']]}，推测目标方{words[change['orientation']]}。")
        if self.lessons:
            drift = max(ev['mixture']['drift'] for ev in self.lessons)
            summary.append(f'历次封存的读出分量最大绝对偏差 {drift:.2e}。')
        return '\n'.join(summary)


def main() -> int:
    parser = argparse.ArgumentParser(description='E45 中文纠正与个人指导棋。')
    parser.add_argument('--file', type=Path, required=True, help='工程外的个人档案路径')
    parser.add_argument('--new', action='store_true', help='新建个人档案，不覆盖已有文件')
    parser.add_argument('--report', action='store_true', help='只读重放并显示教学与回访记录')
    parser.add_argument('--seed', type=int, default=45071, help='新建时的棋谱种子')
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
        print('选取私下指定棋色当前归属更高或从指定时刻起增量更大的点。回访时请沿用原课的含义和棋色。')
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
            elif cmd[0] in ('/teach-time', '/teach-area') and len(cmd) >= 2:
                if encoder is None:
                    encoder = local_encoder(args.device)
                axis = int(cmd[0] == '/teach-area')
                x = semantic(axis,' '.join(cmd[1:]),encoder)
                if not room.teach(axis, x):
                    return 0
            elif cmd[0] in ('/time', '/area') and len(cmd) == 3:
                axis = int(cmd[0] == '/area')
                name(axis, cmd[1])
                if encoder is None:
                    encoder = local_encoder(args.device)
                x = semantic(1-axis, cmd[2], encoder)
                print('学生理解的明示项为', VALUES[1-axis][int(np.argmax(room.scores(x)))])
                if input('开课请输入 y，其他键取消 > ').strip().lower() != 'y':
                    continue
                if not room.start(axis, cmd[1], x):
                    return 0
            else:
                print(GUIDE)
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
