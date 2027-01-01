"""E42B private diagnostic. Teach a persistent shorthand and a fresh side by choices only."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import numpy as np

from experiments import strait41_live as previous
from experiments.estuary38_coach import ROOT, check, coord, diagram, env, packed, read_file
from experiments.inlet40_words_live import WEIGHTS, local_encoder
from experiments.strait41_live import VALUES, model_id, name, parse
from mqr.studies.crossing42_compact import Compact
from mqr.studies.crossing42_student import ARMS, Student

FORMAT = 'crossing42-private/2'


def _predictor():
    import torch
    from experiments.crossing42_predict import Predictor

    torch.set_num_threads(1)
    return Predictor('rank', device='cpu')


def fingerprint(weights: dict, compact: bool = False) -> str:
    """Bind private replay to both frozen models and the exact action and learning code."""
    sources = [Path(__file__), Path(previous.__file__)]
    sources += [ROOT/f'mqr/studies/{s}.py' for s in (
        'crossing42_student', 'crossing42_rank', 'strait41_tape', 'strait41_space')]
    sources += [ROOT/f'experiments/{s}.py' for s in (
        'crossing42_predict', 'crossing42_fit', 'strait41_fit', 'inlet40_change')]
    if compact:
        sources.append(ROOT/'mqr/studies/crossing42_compact.py')
    codes = [sha256(p.read_bytes()).hexdigest() for p in sources]
    return sha256(packed([FORMAT, previous.fingerprint(), weights, *codes])).hexdigest()


def display(event: dict, decision: dict, prefix: list[int]) -> str:
    """Show the three positions before the committed action without revealing it."""
    axis, review = event['axis'], event['review']
    title = f'回访第 {review} 课，请沿用该课的目标方' if review else '教学，请保持本课目标方不变'
    pair = decision['pair']
    lines = [f"第 {decision['game']+1} 盘，第 {decision['turn']+1} 次判断。{title}。",
             f"{name(axis,event['label'])} ／ {VALUES[1-axis][event['explicit']]}",
             '当前、四手前、八手前。X 黑，O 白，数字标出两个候选位置。']
    boards = [diagram(tuple(env.restore(prefix[:len(prefix)-lag]).board), pair) for lag in (0, 4, 8)]
    lines.extend('   '.join(row) for row in zip(*boards, strict=True))
    lines.append(f'1 = {coord(pair[0])}，2 = {coord(pair[1])}。黑棋已落子，答复后揭示。')
    return '\n'.join(lines)


class CompactProfile(Compact):
    """Materialize a temporary view for reports only. No second probability store."""

    @property
    def shared(self) -> dict:
        profiles = {k:self.distribution(k) for k in self.latest}
        if self.active is not None:
            profiles[self.active] = self.distribution(self.active)
        return profiles


class Room(previous.Room):
    """Keep the E41 journal protocol, with independent weights, decisions and file version."""

    def __init__(self, path: Path, *, new: bool = False, seed: int = 42071, policy: str = 'bank',
                 compact: bool = False):
        self.path = path.expanduser()
        check(not self.path.resolve().is_relative_to(ROOT), '请将个人记录保存在工程外')
        self.version = None
        self.predictor = _predictor()
        weights = dict(qwen=WEIGHTS, rank=self.predictor.fingerprints)
        if new:
            self.data = dict(format=FORMAT, contract=fingerprint(weights,compact), weights=weights,
                             compact=compact,
                             seed=seed, policy=policy, events=[])
        else:
            raw = read_file(self.path)
            saved = json.loads(raw)
            self.data = saved['data']
            check(type(self.data.get('compact')) is bool and self.data['format']==FORMAT,
                  '本入口需要第二版 E42 个人档案')
            check(not compact or self.data['compact'], '已有档案使用普通存储，不能在恢复时切换')
            check(self.data['contract'] == fingerprint(weights,self.data['compact'])
                  and self.data['weights'] == weights
                  and saved['sha256'] == sha256(packed(self.data)).hexdigest(),
                  '档案版本、参数或校验不匹配')
            self.version = sha256(raw).digest()
        self.seed = self.data['seed']
        check(type(self.seed) is int and 0 <= self.seed < 10**8 and self.data['policy'] in ARMS,
              '种子或策略错误')
        actor = CompactProfile if self.data['compact'] else Student
        self.student = actor(self.data['policy'])
        self.events = self.data['events']
        self.lessons = []
        self.games = 0
        self.ready = False
        if new:
            self.save()

    def report(self) -> str:
        mode = '紧凑正交环' if self.data['compact'] else '标准正交环'
        return f'{mode}，学习数组 {self.student.memory()} 字节。\n'+super().report()

    def _answer(self, event: dict, decision: dict, prefix: list[int], delta: np.ndarray,
                ask, show, readonly: bool) -> bool:
        """Save the irreversible choice first. Consume at most one bit for this comparison."""
        rows = event['rows']
        j = 8*decision['game'] + decision['turn']
        buy = decision['buy']
        prompt = bool(event['review']) or buy
        closed = event['end'] is not None
        if j == len(rows):
            check(not closed, '缺少已结课记录')
            if readonly:
                return False
            rows.append(dict(decision=decision, bit=None if prompt else -2, step=None))
            if prompt:
                self.save()
        row = rows[j]
        check(decision == row['decision'], '无法复现既有行动')
        pending = row['bit'] is None
        if pending:
            check(not closed and prompt and j+1 == len(rows) and row['step'] is None,
                  '未答问题次序错误')
            if readonly:
                return False
            show(display(event, decision, prefix))
            while True:
                reply = ask('选择 1 / 2，s 跳过，q 暂停 > ').strip().lower()
                if reply == 'q':
                    return False
                if reply in ('1', '2', 's'):
                    break
            row['bit'] = -1 if reply == 's' else int(reply)-1
        bit = row['bit']
        check(type(bit) is int and (bit in (-1, 0, 1) if prompt else bit == -2),
              '错误的答复记录')
        step = self.student.update(delta, bit) if buy and bit >= 0 else None
        if pending:
            row['step'] = step
            self.save()
            suffix = f'，本步变动 {step[0]:.4f}' if step else ''
            show(f"学生选择 {decision['action']+1}{suffix}。")
        check(step == row['step'], '更新无法复现')
        return True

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
        before = deepcopy(self.student)
        if not review:
            self.student.begin(alias)
        styles = random.Random(f'private42/{self.seed}/{self.games}').sample(range(3), 1 if review else 2)
        games = []
        for g, style in enumerate(styles):
            n = self.games + g
            board, _ = env.beginning(21000000+self.seed, n, None)
            opts = random.Random(921000000+self.seed*100+n)
            visits = np.zeros(100, int)
            while not board.game_over:
                depth = len(board.move_history)
                check(depth < 424, '未双停')
                if depth not in env.TIMES:
                    board.play(env.prism_engine.old.filler(board, style, opts, visits))
                    continue
                k = env.TIMES.index(depth)
                pts = env.menu(board, random.Random(931000000+self.seed*1000+n*10+k), 16)
                prefix = board.move_history.copy()
                x = self.predictor.menu(prefix, axis, explicit, pts)
                ij, act, buy, gain = self.student.choose(x, pts, review-1 if review else None)
                check(not (review and buy), '回访禁止教学')
                pair = [pts[i] for i in ij]
                board.play(pair[act])
                delta = x[ij[1]]-x[ij[0]]
                decision = dict(game=g, turn=k, pair=pair, action=act, buy=buy,
                                digest=sha256(packed([board.move_history, pts, gain,
                                                      delta.tolist()])).hexdigest())
                if not self._answer(event, decision, prefix, delta, ask, show, readonly):
                    return False
            check(board.move_history[-2:] == [100, 100], '未双停')
            games.append(board.move_history)
        check(len(event['rows']) == len(games)*8, '行动数异常')
        index = review
        if review:
            check(model_id(before) == model_id(self.student), '回访改变学生')
        elif self.student.cards:
            self.student.seal()
            self.lessons.append(event)
            index = len(self.lessons)
        else:
            self.student = before
        self.games += len(games)
        summary = dict(index=index, games=games, model=model_id(self.student))
        if event['end'] is not None:
            check(event['end'] == summary, '封存结果不一致')
        elif readonly:
            return False
        else:
            event['end'] = summary
            self.save()
            if not index:
                show('没有教学答复，已恢复课前状态。')
            elif not review:
                show(f'已封存第 {index} 课。请自行记住本课目标方，以便回访。')
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description='E42B 独立诊断课堂，每课重新推断目标方')
    parser.add_argument('--file', type=Path, required=True)
    parser.add_argument('--new', action='store_true')
    parser.add_argument('--compact', action='store_true', help='用环中封存的后验代替独立概率表')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda', help='仅用于 Qwen')
    parser.add_argument('--policy', choices=ARMS, default='bank')
    parser.add_argument('--seed', type=int, default=42071)
    args = parser.parse_args()
    try:
        check(not (args.new and args.report), '只读报告不创建新档案')
        room = Room(args.file, new=args.new, seed=args.seed, policy=args.policy, compact=args.compact)
        if args.report:
            room.resume(readonly=True)
            print(room.report())
            return 0
        print('E42B 独立诊断。每课私下选定黑方或白方，两盘内保持不变。请勿在指令中写入目标方。')
        print('比较目标方的当前归属，或从指定过去到现在的归属增量。只需指出较高的点。')
        if not room.resume():
            return 0
        print(room.report())
        print('例如 /time 青 取上下左右邻点的平均 或 /area 紫 退到四手前。只将后面的说明交给本地模型。')
        print('复用简称时保持含义不变。/audit 1 沿用第 1 课的目标方，仅检查一盘。/report 查看，/q 退出。')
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
