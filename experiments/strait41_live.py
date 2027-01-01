"""Private E41B classroom. The only teacher is a person at the local terminal."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from typing import Callable

import numpy as np

from experiments.estuary38_coach import (
    Classroom, LIMIT, ROOT, SnapshotRing, check, coord, diagram, env, packed, read_file,
)
from experiments.inlet40_words_live import WEIGHTS, local_encoder
from mqr.studies.strait41_alias import ARMS, Lexicon, menu

FORMAT = 'strait41-private/1'
SLOTS = ('时间', '区域')
VALUES = (('当前', '四手变化', '八手变化'), ('本点', '十字邻点平均', '斜邻平均'))


def fingerprint() -> str:
    sources = [Path(__file__), ROOT/'mqr/go.py']
    sources += [ROOT/f'mqr/studies/{s}.py' for s in (
        'strait41_alias', 'sound39_student', 'cove_student', 'berth_student',
        'estuary38_student', 'harbor_engine', 'keel_agent', 'arc_engine', 'buoyant_engine')]
    sources += [ROOT/f'experiments/{s}.py' for s in (
        'estuary38_coach', 'inlet40_words_live', 'berth_text', 'loom_encode', 'bridge_qwen',
        'relay_consolidate', 'berth_board', 'shoal_engine', 'loom_engine', 'keel_play')]
    return sha256(packed([WEIGHTS, *[sha256(p.read_bytes()).hexdigest() for p in sources]])).hexdigest()


def parse(axis: int, cue: str, encoder: Callable) -> list[float]:
    """Use only the natural-language clause, keeping the private nickname out of Qwen."""
    check(axis in (0, 1) and 0 < len(cue.strip()) <= 256, '请提供 1 至 256 字的另一项说明')
    x = np.asarray(encoder(cue.strip()), float)
    check(x.shape == (2, 3) and np.isfinite(x).all(), '无效的语义分数')
    return x[1-axis].tolist()


def name(axis: int, label: str) -> str:
    check(type(axis) is int and axis in (0, 1) and isinstance(label, str) and
          1 <= len(label) <= 24 and label.isprintable() and not any(c.isspace() for c in label),
          '请使用不含空格的 1 至 24 字简称')
    return SLOTS[axis] + '·' + label


def model_id(student: Lexicon) -> str:
    """Fingerprint the deployed posterior and sealed blocks, excluding active questions."""
    return sha256(packed([student.policy, student.aliases,
                          {k: v.tolist() for k, v in student.shared.items()},
                          [v.tolist() for v in student.blocks]])).hexdigest()


def display(event: dict, decision: dict, ring: SnapshotRing) -> str:
    axis = event['axis']
    pair = decision['pair']
    lines = [f"第 {decision['game']+1} 盘，第 {decision['turn']+1} 次判断。"
             + ('回访不训练' if event['review'] else '教学'),
             f"{name(axis,event['label'])} ／ {VALUES[1-axis][event['explicit']]}",
             '当前、四手前、八手前（都在本次落子之前）。X 黑，O 白，数字标出候选位置。']
    boards = [diagram(tuple(ring.read(i)[0].board), pair) for i in range(3)]
    lines.extend('   '.join(row) for row in zip(*boards, strict=True))
    lines.append(f'1 = {coord(pair[0])}，2 = {coord(pair[1])}。黑棋已落子，答复后揭示。')
    return '\n'.join(lines)


class Room:
    """Replay all committed action/answer pairs before accepting a new action."""

    def __init__(self, path: Path, *, new: bool = False, seed: int = 41071, policy: str = 'bank'):
        self.path = path.expanduser()
        check(not self.path.resolve().is_relative_to(ROOT), '请将个人记录保存在工程外')
        self.version = None
        contract = fingerprint()
        if new:
            self.data = dict(format=FORMAT, contract=contract, seed=seed, policy=policy, events=[])
        else:
            raw = read_file(self.path)
            saved = json.loads(raw)
            self.data = saved['data']
            check(self.data['format'] == FORMAT and self.data['contract'] == contract and
                  saved['sha256'] == sha256(packed(self.data)).hexdigest(), '版本或校验不匹配')
            self.version = sha256(raw).digest()
        self.seed = self.data['seed']
        check(type(self.seed) is int and 0 <= self.seed < 10**8 and self.data['policy'] in ARMS,
              '种子或策略错误')
        self.student = Lexicon(self.data['policy'])
        self.events = self.data['events']
        self.lessons = []
        self.games = 0
        self.ready = False
        if new:
            self.save()

    def save(self) -> None:
        Classroom.save(self)

    def resume(self, ask=input, show=print, *, readonly: bool = False) -> bool:
        """Rebuild posterior and guards. Never prompt or save during read-only inspection."""
        check(not self.ready and self.student.active is None and not self.lessons and not self.games,
              '请重新打开再恢复')
        for j, event in enumerate(self.events):
            check(event['end'] is not None or j == len(self.events)-1, '过早中止的历史课')
            if not self._run(event, ask, show, readonly):
                return False
        self.ready = True
        return True

    def start(self, axis: int, label: str, scores: list[float], ask=input, show=print) -> bool:
        """Start two games using only the explicit axis scores and the nickname."""
        name(axis, label)
        x = np.asarray(scores, float)
        check(x.shape == (3,) and np.isfinite(x).all(), '无效的语义分数')
        return self._add(dict(axis=axis, label=label, scores=x.tolist(),
                              explicit=int(x.argmax()), review=0), ask, show)

    def review(self, lesson: int, ask=input, show=print) -> bool:
        """Recall a sealed one-based lesson for eight new comparisons without training."""
        check(type(lesson) is int and 1 <= lesson <= len(self.lessons), '请使用已封存的课号')
        prior = self.lessons[lesson-1]
        return self._add(dict(axis=prior['axis'], label=prior['label'], scores=prior['scores'],
                              explicit=prior['explicit'], review=lesson), ask, show)

    def _add(self, event: dict, ask, show) -> bool:
        check(self.ready and len(packed(self.data))+32000 < LIMIT, '请先恢复或检查存档空间')
        self.ready = False
        event.update(rows=[], end=None)
        self.events.append(event)
        self.save()
        self.ready = self._run(event, ask, show, False)
        return self.ready

    def _run(self, event: dict, ask, show, readonly: bool) -> bool:
        axis, explicit, review = (event[k] for k in ('axis', 'explicit', 'review'))
        alias = name(axis, event['label'])
        scores = np.asarray(event['scores'], float)
        check(scores.shape == (3,) and np.isfinite(scores).all() and explicit == int(scores.argmax()),
              '无法恢复语义选择')
        check(type(review) is int and 0 <= review <= len(self.lessons), '无效课号')
        if review:
            old = self.lessons[review-1]
            check(all(event[k] == old[k] for k in ('axis', 'label', 'scores', 'explicit')), '回访错课')
        previous = deepcopy(self.student)
        if not review:
            self.student.begin(alias)
        styles = random.Random(f'private41/{self.seed}/{self.games}').sample(range(3), 1 if review else 2)
        rows, games = event['rows'], []
        completed = event['end'] is not None
        for g, style in enumerate(styles):
            n = self.games + g
            board, delay = env.beginning(19000000+self.seed, n, None)
            ring = SnapshotRing()
            opts = random.Random(901000000+self.seed*100+n)
            visits = np.zeros(100, int)
            while not board.game_over:
                depth = len(board.move_history)
                check(depth < 424, '未双停')
                if depth <= 48 and depth % 4 == 0:
                    ring.push(board, delay)
                if depth not in env.TIMES:
                    point = env.prism_engine.old.filler(board, style, opts, visits)
                    board.play(point)
                    delay.push(point)
                    continue
                k = env.TIMES.index(depth)
                j = 8*g + k
                pts = env.menu(board, random.Random(911000000+self.seed*1000+n*10+k), 16)
                x = menu(ring, axis, explicit, pts)
                ij, act, buy, gain = self.student.choose(x, pts, review-1 if review else None)
                pair = [pts[i] for i in ij]
                board.play(pair[act])
                delay.push(pair[act])
                delta = x[ij[1]]-x[ij[0]]
                decision = dict(game=g, turn=k, pair=pair, action=act, buy=buy,
                                digest=sha256(packed([board.move_history, pts, gain,
                                                      delta.tolist()])).hexdigest())
                if j == len(rows):
                    check(not completed, '缺少已结课记录')
                    if readonly:
                        return False
                    rows.append(dict(decision=decision, bit=None if review or buy else -2, step=None))
                    if review or buy:
                        self.save()
                row = rows[j]
                check(decision == row['decision'], '无法复现既有行动')
                pending = row['bit'] is None
                if pending:
                    check(not completed and (review or buy) and j+1 == len(rows) and row['step'] is None,
                          '未答问题次序错误')
                    if readonly:
                        return False
                    show(display(event, decision, ring))
                    while True:
                        reply = ask('选择 1 / 2，s 跳过，q 暂停 > ').strip().lower()
                        if reply == 'q':
                            return False
                        if reply in ('1', '2', 's'):
                            break
                    row['bit'] = -1 if reply == 's' else int(reply)-1
                bit = row['bit']
                check(type(bit) is int and (bit in (-1, 0, 1) if review or buy else bit == -2),
                      '错误的付款记录')
                step = self.student.update(delta, bit) if buy and bit >= 0 else None
                if pending:
                    row['step'] = step
                    self.save()
                    suffix = f'，本步变动 {step[0]:.4f}' if step else ''
                    show(f'学生选择 {act+1}{suffix}。')
                check(step == row['step'], '更新无法复现')
            check(board.move_history[-2:] == [100, 100], '未双停')
            games.append(board.move_history)
        check(len(rows) == len(games)*8, '行动数异常')
        index = review
        if review:
            check(model_id(previous) == model_id(self.student), '回访改变学生')
        elif self.student.cards:
            self.student.seal()
            self.lessons.append(event)
            index = len(self.lessons)
        else:
            self.student = previous
        self.games += len(games)
        summary = dict(index=index, games=games, model=model_id(self.student))
        if completed:
            check(event['end'] == summary, '封存结果不一致')
        elif readonly:
            return False
        else:
            event['end'] = summary
            self.save()
            if not index:
                show('没有教学答复，未更新或封存。')
            elif not review:
                show(f'已封存第 {index} 课。')
        return True

    def report(self) -> str:
        """Online pre-answer hits and separate fresh reviews, including skipped responses."""
        output = [f'策略 {self.student.policy}，已封存 {len(self.lessons)} 课，'
                  f'完成 {self.games} 盘，记忆块 {len(self.student.blocks)}。']
        bills = [0, 0]
        for event in self.events:
            rows = event['rows']
            paid = [r for r in rows if r['bit'] is not None and r['bit'] >= 0]
            correct = sum(r['decision']['action'] == r['bit'] for r in paid)
            skipped = sum(r['bit'] == -1 for r in rows)
            bills[bool(event['review'])] += len(paid)
            end = event['end']
            title = '未完成' if not end else ('回访' if event['review'] else '教学')+str(end['index'] or '未封存')
            output.append(f"{title} {name(event['axis'],event['label'])} ／ "
                          f"{VALUES[1-event['axis']][event['explicit']]}，"
                          f"答复前命中 {correct}/{len(paid)}，跳过 {skipped}。")
        for alias, p in self.student.shared.items():
            values = VALUES[int(alias.startswith('区域'))]
            output.append(alias+'  '+'，'.join(f'{k} {v:.1%}' for k,v in zip(values,p,strict=True)))
        output.append(f'收到教学 {bills[0]} 位，回访 {bills[1]} 位。仅教学答复用于更新。')
        return '\n'.join(output)


def main() -> int:
    parser = argparse.ArgumentParser(description='E41B 个人简称指导棋')
    parser.add_argument('--file', type=Path, required=True)
    parser.add_argument('--new', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--policy', choices=ARMS, default='bank')
    parser.add_argument('--seed', type=int, default=41071)
    args = parser.parse_args()
    try:
        check(not (args.new and args.report), '只读报告不创建新档案')
        room = Room(args.file, new=args.new, seed=args.seed, policy=args.policy)
        if args.report:
            room.resume(readonly=True)
            print(room.report())
            return 0
        if not room.resume():
            return 0
        print(room.report())
        print('例如 /time 青 取上下左右邻点的平均 或 /area 紫 退到四手前。只将后面的说明交给本地模型。')
        print('按自己给简称的含义选择黑方归属较高的点。涉及过去时，选择从当时到现在增加较多的点。')
        print('每课两盘。/audit 1 唤醒第 1 课，仅检查一盘。/report 查看，/q 退出。')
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
                if not 1 <= int(cmd[1]) <= len(room.lessons):
                    print('请输入已封存课号。')
                    continue
                if not room.review(int(cmd[1])):
                    return 0
            elif cmd[0] in ('/time', '/area') and len(cmd) == 3:
                axis = int(cmd[0] == '/area')
                name(axis, cmd[1])
                if encoder is None:
                    encoder = local_encoder(args.device)
                scores = parse(axis, cmd[2], encoder)
                print('学生理解的另一项为', VALUES[1-axis][int(np.argmax(scores))])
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
