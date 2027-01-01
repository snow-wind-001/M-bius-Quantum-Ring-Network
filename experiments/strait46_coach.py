"""Private E46 teaching with reversible name changes and committed Go actions."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from experiments import soundings45_coach as previous
from experiments.estuary38_coach import ROOT, check, packed, read_file
from experiments.strait41_live import name
from mqr.studies.strait46_student import Student


FORMAT = 'strait46-private/1'
POLICY = 'switch'
GUIDE = """可输入 /time 青 取候选点正上、下、左、右紧邻各点的平均
请私下约定简称表示当前、四手变化或八手变化，并选定关注黑方或白方。
每课一盘，同一课保持约定。下次可以改变同名的含义，也可以恢复旧义。
请自行记下课号、约定与区域句。仅区域句交给本机 Qwen，不要输入答案或个人信息。
根据落子前棋面，选目标方归属更高或相对约定时刻增加更多的点。
每盘八次指定行动。通常教学 2 到 4 答，1 或 2 反馈，s 跳过，q 暂停。
/audit 1 以第 1 课原约定回访一盘，/report 查看，/help 帮助，/q 退出。"""


def fingerprint(weights: dict) -> str:
    """Bind the deployed policy, both journal implementations and frozen networks."""
    files = [Path(__file__), Path(previous.__file__), ROOT/'mqr/studies/strait46_student.py']
    hashes = [sha256(p.read_bytes()).hexdigest() for p in files]
    return sha256(packed([FORMAT, POLICY, previous.fingerprint(weights), hashes])).hexdigest()


def model_id(student: Student) -> str:
    """Include the three-way route in addition to the E45 posterior and blocks."""
    zone = student.zone.tolist() if student.active is not None else None
    return sha256(packed([previous.model_id(student), student.route.tolist(), zone])).hexdigest()


def confidence(student: Student) -> list[float]:
    """Source weights in the order latest, earlier, reset."""
    p = np.asarray(student.confidence(), dtype=float)
    check(p.shape == (3,) and np.isfinite(p).all() and p.min() >= 0
          and abs(p.sum()-1) < 1.e-10, '三项来源权重无效')
    return p.tolist()


class Room(previous.Room):
    """Use E45 actions, review, rollback, and atomic storage with an E46 student."""

    def __init__(self, path: Path, *, new: bool = False, seed: int = 46071):
        self.path = path.expanduser()
        check(not self.path.resolve().is_relative_to(ROOT), '请将个人记录保存在工程外')
        self.version = None
        self.predictor = previous._predictor()
        weights = dict(qwen=previous.WEIGHTS, more=self.predictor.fingerprints.copy())
        contract = fingerprint(weights)
        if new:
            self.data = dict(format=FORMAT, policy=POLICY, contract=contract, weights=weights,
                             seed=seed, events=[])
        else:
            raw = read_file(self.path)
            saved = json.loads(raw)
            self.data = saved['data']
            check(self.data['format'] == FORMAT and self.data['policy'] == POLICY,
                  '请使用 E46 改义课堂的独立档案')
            check(self.data['weights'] == weights and self.data['contract'] == contract
                  and saved['sha256'] == sha256(packed(self.data)).hexdigest(),
                  '档案版本、参数或校验不匹配')
            self.version = sha256(raw).digest()
        self.seed = self.data['seed']
        self.events = self.data['events']
        check(type(self.seed) is int and 0 <= self.seed < 10**8 and type(self.events) is list,
              '无效的种子或教学日志')
        self.student = Student(POLICY)
        self.lessons = []
        self.games = 0
        self.ready = False
        self._opened = False
        if new:
            self.save()

    def _closure(self, event: dict) -> dict:
        route = confidence(self.student) if event['end']['post'] is not None else None
        return dict(model=model_id(self.student), route=route)

    def save(self) -> None:
        """Persist route checkpoints in the same atomic write as their E45 row or seal."""
        if self.events:
            event = self.events[-1]
            if event['end'] is not None:
                event['closure'] = self._closure(event)
            elif event['rows']:
                row = event['rows'][-1]
                row['after'] = model_id(self.student) if row['bit'] is not None else None
        super().save()

    def _answer(self, event: dict, decision: dict, delta: np.ndarray,
                ask, show, readonly: bool) -> bool:
        index = decision['turn']
        rows = event['rows']
        if index < len(rows) and rows[index]['bit'] is None:
            check(rows[index]['after'] is None, '未答题已有更新')
        decision['before'] = model_id(self.student)
        complete = super()._answer(event, decision, delta, ask, show, readonly)
        if complete:
            check(rows[index]['after'] == model_id(self.student), '更新后来源与记忆不一致')
        return complete

    def _run(self, event: dict, ask, show, readonly: bool) -> bool:
        check(('closure' in event) == (event['end'] is not None), '封存状态不完整')
        before = model_id(self.student)
        if not super()._run(event, ask, show, readonly):
            return False
        check(packed(event['closure']) == packed(self._closure(event)), '结课来源无法复现')
        if event['end']['post'] is None:
            check(before == model_id(self.student), '回访或跳过导致来源发生变化')
        return True

    def report(self) -> str:
        """Report what the student inferred, without access to any private labels."""
        lines = [super().report()]
        if self.lessons:
            lines.append('时间来源权重，缺失的历史用均匀分布代替。权重不代表改义概率。')
            for j, event in enumerate(self.lessons, 1):
                latest, earlier, reset = event['closure']['route']
                lines.append(f"第 {j} 课 {event['label']}　继承最近 {latest:.1%}，"
                             f'取用更早经验 {earlier:.1%}，从头判断 {reset:.1%}。')
        return '\n'.join(lines)


def teach(room: Room, device: str) -> None:
    """Prompt for new lessons only after resuming any unanswered commitment."""
    print(GUIDE)
    if not room.resume():
        return
    print(room.report())
    encoder = None
    while True:
        cmd = input('> ').split(maxsplit=2)
        if not cmd:
            continue
        if cmd == ['/q']:
            return
        if cmd == ['/help']:
            print(GUIDE)
            continue
        if cmd == ['/report']:
            print(room.report())
            continue
        if cmd[0] == '/time' and len(cmd) == 3:
            try:
                name(0, cmd[1])
                text = previous.clause(cmd[2])
            except ValueError as exc:
                print(exc)
                continue
            print('区域句编号', sha256(text.encode()).hexdigest()[:10])
            if input('已私下确定本课含义和目标方后，输入 y 开课，其他键取消 > ').strip().lower() != 'y':
                continue
            if encoder is None:
                encoder = previous.local_encoder(device)
            if not room.start(cmd[1], text, previous.parse(encoder, text)):
                return
        elif cmd[0] == '/audit' and len(cmd) == 2 and cmd[1].isdecimal() and len(cmd[1]) <= 6:
            index = int(cmd[1])
            if not 1 <= index <= len(room.lessons):
                print('请输入已封存的课号。')
                continue
            if not room.review(index):
                return
        else:
            print('可用 /time 简称 区域说明、/audit 课号、/report、/help 或 /q。')
            continue
        print(room.report())


def main() -> int:
    cli = argparse.ArgumentParser(description='E46 同名改义与恢复，私有指导棋')
    cli.add_argument('--file', required=True, type=Path, help='工程外的独立私有文件')
    cli.add_argument('--new', action='store_true', help='新建档案，不覆盖现有文件')
    cli.add_argument('--report', action='store_true', help='只读重放，不追问')
    cli.add_argument('--device', choices=('cuda', 'cpu'), default='cuda', help='仅用于 Qwen')
    cli.add_argument('--seed', type=int, default=46071)
    args = cli.parse_args()
    try:
        check(not (args.new and args.report), '只读报告不创建新文件')
        room = Room(args.file, new=args.new, seed=args.seed)
        if args.report:
            room.resume(readonly=True)
            print(room.report())
        else:
            teach(room, args.device)
        return 0
    except (KeyboardInterrupt, EOFError):
        print('已暂停，重新打开档案可继续。')
        return 0
    except (OSError, ValueError, TypeError, KeyError, IndexError, AssertionError, RuntimeError) as exc:
        print(f'停止操作。{exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
