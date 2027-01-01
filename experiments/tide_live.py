"""E12 local terminal. The teacher returns only the requested binary verdicts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable

import numpy as np
import torch

from experiments.stride_arena import draw
from experiments.tide_coach import Live
from experiments.tide_online import DATA, ROOT, TRIPLES, course, digest, inputs, label
from mqr.studies.compose_student import sign
from mqr.studies.tide_language import NAMES, bodies

SEED = 13301
ORIGIN = 507140000


def describe(moves: list[int]) -> str:
    def point(p):
        return 'ABCDEFGHJK'[p % 10]+str(p//10+1)
    return '  '.join(f'{i//4+1}段 '+','.join(map(point, moves[i:i+4])) for i in range(0, 20, 4))


def manual(moves: np.ndarray, action: np.ndarray, rows: list[int]) -> list[bool]:
    """Show only requested rows, never ask for an answer while the learner can change its action."""
    correct = []
    for i in rows:
        print(f'第 {i+1} 行，段内依次黑白黑白。{describe(moves[i].tolist())}')
        print('学生选了', 'A（是）' if action[i] > 0 else 'B（否）')
        while True:
            result = input('正确输入 y，错误输入 n > ').strip().lower()
            if result in ('y', 'n'):
                correct.append(result == 'y')
                break
    return correct


def interact(live: Live, triple: tuple, point_seed: int, j: int, forms: list,
             judge: Callable) -> dict:
    ep = draw(point_seed, 2*(j % 6))
    live.handle(dict(op='observe', histories=ep.moves.tolist(), teach=True))
    prompt = bodies('TP'[int(j >= 8)], *triple)
    res = live.handle(dict(op='ask', question=prompt))
    action = np.where(np.asarray(res['answer']) == 'A', 1, -1)
    ep.play(action)
    branch, reply = ep.reply()
    f = live.coach.encoder.encode(np.column_stack([ep.moves, reply]))
    follow = np.stack([sign(live.parent.source.book.score(f.base, forms[0][2*(j % 2)+k]))
                       for k in (0, 1)], axis=1)
    ep.finish(follow[np.arange(32), branch])
    verdict = judge(ep, action, res['requested'])
    # The arena accepts a full vector. During manual lessons fill unpurchased rows with
    # inert placeholders and use the purchase mask to exclude them from settlement.
    mask = np.isin(np.arange(32), res['requested'])
    y = action.copy()
    y[mask] = np.where(verdict, action[mask], -action[mask])
    if ep.feedback(y, mask) != verdict or ep.complete != 32:
        raise ArithmeticError('Incorrect transaction order or response')
    result = live.handle(dict(op='feedback', commitment=res['commitment'], correct=verdict))
    return dict(result, requested=res['requested'], feedback=verdict, signed=action.tolist())


def exam(live: Live, ids: list, rules: list, tasks: list, panel: list, family: str) -> dict:
    outputs, counts = [], np.zeros(4, dtype=int)
    for t in tasks:
        for ep in panel:
            live.handle(dict(op='observe', histories=ep.moves.tolist()))
            res = live.handle(dict(op='ask', question=bodies(family, *TRIPLES[ids[t]])))
            a = np.where(np.asarray(res['answer']) == 'A', 1, -1)
            y = label(ep.truth, rules[t])
            truth = np.where(y > 0, live.ids[0], live.ids[1])
            outputs.append(np.asarray([a, res['top_token'], res['rendered']], dtype='<i8'))
            counts += [len(a), (a == y).sum(), (res['top_token'] == truth).sum(),
                       (res['rendered'] == truth).sum()]
    return dict(counts=counts.tolist(), sha256=digest(np.concatenate(outputs, axis=1).tobytes()))


def demo(device: str, dest: Path) -> dict:
    checkpoint = DATA/f'tide_{SEED}_64.e12'
    ids, rules, _ = course(SEED)
    start = perf_counter()
    live = Live(SEED, checkpoint, dest/'mid.e12', device, calibrate=True)
    initial = live.coach.status()
    forms = inputs()[1]
    panel = [draw(ORIGIN+700+k, 24) for k in range(4)]
    tasks = list(range(64, 72))
    old = exam(live, ids, rules, list(range(64)), panel[:1], 'H')
    before = exam(live, ids, rules, tasks, panel, 'U')
    t0 = perf_counter()
    trace = []
    for t in tasks:
        def judge(ep, a, rows):
            return (a[rows] == label(ep.truth, rules[t])[rows]).tolist()
        for j in range(12):
            data = interact(live, TRIPLES[ids[t]], ORIGIN+12*(t-64)+j, j, forms, judge)
            trace.append(dict(triple=ids[t], **data))
            if t == 64 and j == 4:
                mid = live.handle(dict(op='publish'))
                live.resume(dest/'mid.e12', dest/'final.e12')
                if live.coach.status() != dict(mid, saved=None) or mid['window'] != 5:
                    raise RuntimeError('Lost progress in the middle of the first new question')
    end = live.handle(dict(op='publish'))
    elapsed = perf_counter()-t0
    live.resume(dest/'final.e12', dest/'spare.e12')
    proof = live.handle(dict(op='verify',
        witnesses=[draw(ORIGIN+600+k).moves.tolist() for k in range(4)],
        checks=[draw(ORIGIN+610+k, 12).moves.tolist() for k in range(4)]))
    retest = exam(live, ids, rules, list(range(64)), panel[:1], 'H')
    after = {f:exam(live, ids, rules, tasks, panel, f) for f in 'TPHU'}
    if retest != old or sum(x['paid'] for x in trace) != end['paid']-initial['paid']:
        raise RuntimeError('Old actions changed or new payments were lost')
    return dict(initial=initial, mid=mid, end=end, trace=trace, proof=proof, before=before, after=after,
                old=old, retest=retest, columns=['rows','binary','top','calibrated'], online_seconds=elapsed,
                seconds=perf_counter()-start, checkpoint=digest(checkpoint.read_bytes()))


def teach(device: str, checkpoint: Path, output: Path, triple: tuple, seed: int,
          *, qr: bool = False) -> None:
    if output.exists() or output.suffix != '.e12' or not output.parent.is_dir():
        raise ValueError('请在已有目录中指定尚不存在的新 .e12 文件')
    live = Live(seed, checkpoint, output, device)
    forms = inputs()[1]
    pos = live.coach.student
    if (len(set(triple)) != 3 or any(w < 0 or w >= 10 for w in triple)
            or triple in pos.ledger or (pos.current is not None and pos.current != triple)
            or len(set(pos.preferred[list(triple)]//4)) != 3):
        raise ValueError('需选择三个对应不同历史段的未结课代号，已开始的题请保持原名称')
    if qr and pos.qr_from is None:
        pos.enable_qr()
    print('本题代号', '、'.join(NAMES[w] for w in triple))
    print('为三个代号各选不同的一段，分别固定判断该段第一枚黑子在上半区（6–10）或右半区（F–K）。')
    print('条件成立记 +1，否则记 −1。三个数的乘积为正选 A，为负选 B。可整题反向，标准须固定。')
    for j in range(pos.j, 12):
        print(f'第 {j+1}/12 窗')
        info = interact(live, triple, ORIGIN+10000*(seed-13300)+12*TRIPLES.index(triple)+j,
                        j, forms, lambda ep,a,rows:manual(ep.moves, a, rows))
        print('本窗反馈', info['paid'])
    print(json.dumps(info['decision'], ensure_ascii=False))
    print(json.dumps(live.handle(dict(op='publish')), ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=SEED, choices=range(13301, 13333))
    p.add_argument('--names', nargs=3, choices=NAMES)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--demo', action='store_true')
    p.add_argument('--qr', action='store_true', help='Preserve the old lessons and use QR for future updates')
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    if args.demo:
        if args.seed != SEED or args.names or args.checkpoint or args.output or args.qr:
            p.error('The reproducible demo has a fixed seed and uses temporary files')
        with TemporaryDirectory() as dst:
            report = demo(args.device, Path(dst))
        (ROOT/'analysis/results/tide_live.json').write_text(json.dumps(report, allow_nan=False))
        print(report['initial'], report['end'], report['old'], report['before'], report['after'])
    else:
        if not args.names or not args.output or not args.checkpoint:
            p.error('Supply --checkpoint, --output and --names or choose --demo')
        teach(args.device, args.checkpoint, args.output,
              tuple(sorted(NAMES.index(w) for w in args.names)), args.seed, qr=args.qr)
