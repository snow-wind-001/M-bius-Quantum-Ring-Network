"""Offline E38 human coach. The student plays before asking for one binary preference."""
from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import stat
import sys
import tempfile

import numpy as np

from experiments import berth_board as env
from mqr.studies.estuary38_student import SnapshotRing, Student, features

TIME, SPACE = (tuple(t for group in axis for t in group) for axis in env.lang.CUES)
COL = 'ABCDEFGHJK'
ROOT = Path(__file__).resolve().parents[1]
LIMIT = 4*1024*1024


def check(ok: bool, text: str) -> None:
    if not ok:
        raise ValueError(text)


def packed(data) -> bytes:
    return json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,
                      separators=(',',':')).encode()


def contract() -> str:
    files = [Path(__file__),env.lang.FILE,Path(env.lang.__file__),ROOT/'mqr/go.py']
    files.extend(ROOT/f'mqr/studies/{s}.py' for s in (
        'estuary38_student','berth_student','cove_student','keel_agent','harbor_engine',
        'buoyant_engine','arc_engine'))
    files.extend(ROOT/f'experiments/{s}.py' for s in (
        'berth_board','shoal_engine','loom_engine','arc_engine'))
    return sha256(b''.join(sha256(p.read_bytes()).digest() for p in files)).hexdigest()


def read_file(path: Path) -> bytes:
    info = path.lstat()
    check(stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid() and info.st_mode&0o077==0
          and 0 < info.st_size <= LIMIT,'需要本人保管的私有普通文件，权限应为 600')
    with path.open('rb') as f:
        data = f.read(info.st_size+1)
    check(len(data)==info.st_size,'存档正在变化')
    return data


def coord(point: int) -> str:
    return COL[point%10]+str(10-point//10) if point < 100 else '停'


def diagram(stones: tuple, pair: tuple) -> list[str]:
    """Keep a marked historical stone visible, including its original color."""
    lines = ['    '+' '.join(f' {s}' for s in COL)]
    for r in range(10):
        cells = []
        for p in range(10*r,10*r+10):
            mark = str(pair.index(p)+1) if p in pair else ' '
            cells.append(mark+{0:'.',1:'X',-1:'O'}[stones[p]])
        lines.append(f'{10-r:>2}  '+' '.join(cells))
    return lines


def prompt_text(d: dict) -> str:
    lag,view = d['query']
    pair = d['pair']
    purpose = ('本点','上下左右邻点平均','斜对角邻点平均')[view]
    left = diagram(d['current'],pair)
    right = diagram(d['past'],pair)
    grid = '\n'.join(f'{a}    {b}' for a,b in zip(left,right))
    return (f"\n第 {d['game']+1} 盘 · 第 {d['turn']+1} 次判断 · {' ／ '.join(d['words'])}\n"
            f"黑白交替棋谱（落子前）  {' '.join(map(coord,d['history']))}\n"
            f"当前盘 · {len(d['history'])} 手，黑棋选择前          "
            f"学生查询盘 · {len(d['history'])-4*lag} 手 · {purpose}\n"
            f"{grid}\nX 黑  O 白  . 空  数字标注候选，历史盘可能已有棋子。\n"
            f"候选 1 = {coord(pair[0])}    候选 2 = {coord(pair[1])}    "
            f"黑棋已落 {coord(pair[d['choice']])}，点评只影响后续判断。")


def play(student: Student, words: tuple, query: tuple, seed: int, index: int,
         *, review: bool = False, history_out: list | None = None):
    """Yield each committed move. Feedback applied by the caller precedes the next yield."""
    styles = random.Random(f'court38/{seed}')
    number = index*2+index//3
    for i in range(index):
        styles.sample(range(3),2)
        if i%3==2:
            styles.randrange(3)
    domains = [index%3] if review else styles.sample(range(3),2)
    for game,style in enumerate(domains):
        n = number+game if not review else 500+index
        board, delay = env.beginning(17000000+seed,n,None)
        ring = SnapshotRing()
        rng = random.Random(612000000+100*seed+n)
        seen = np.zeros(100,int)
        while not board.game_over:
            depth = len(board.move_history)
            if depth <= 48 and depth%4==0:
                ring.push(board,delay)
            if depth in env.TIMES:
                t = env.TIMES.index(depth)
                pts = env.menu(board,random.Random(655000000+1000*seed+n*10+t),16)
                x = features(ring,query,pts)
                ij,act,buy,gain = student.choose(x,pts,words if review else None)
                pair = tuple(pts[j] for j in ij)
                old,_ = ring.read(query[0])
                history = tuple(board.move_history)
                current = tuple(board.board)
                board.play(pair[act])
                delay.push(pair[act])
                check(board.move_history[-1]==pair[act] and not (review and buy),'落子顺序异常')
                yield dict(game=game,turn=t,words=words,query=query,history=history,current=current,
                           past=tuple(old.board),pair=pair,choice=act,buy=buy,gain=gain,
                           played=board.move_history[-1],delta=x[ij[1]]-x[ij[0]])
            else:
                point = env.prism_engine.old.filler(board,style,rng,seen)
                board.play(point)
                delay.push(point)
            check(len(board.move_history)<425,'对局过长')
        check(board.move_history[-2:]==[100,100],'未完成双停')
        if history_out is not None:
            history_out.append(list(board.move_history))


def question_id(d: dict) -> str:
    return sha256(packed([d['words'],d['query'],d['game'],d['turn'],d['history'],
                          d['pair'],d['played'],d['buy'],d['delta'].tolist()])).hexdigest()


def key_of(ids: list) -> tuple:
    check(type(ids) is list and len(ids)==2 and all(type(i) is int and 1<=i<=12 for i in ids),
          '时间号和空间号均须在 1 到 12 之间')
    return TIME[ids[0]-1],SPACE[ids[1]-1]


class Classroom:
    """One local log. Recreate prior lectures before resuming the same outstanding move."""

    def __init__(self, path: Path, *, new: bool = False, seed: int = 38101):
        self.path = path
        self.language = env.lang.load()
        self.student = Student('bank')
        self.version = None
        self.digest = contract()
        if new:
            check(type(seed) is int and 0<=seed<10**8,'种子越界')
            self.data = dict(format=1, contract=self.digest, seed=seed, courses=[])
            self.save()
        else:
            raw = read_file(path)
            wrapper = json.loads(raw)
            self.data = wrapper['data']
            check(wrapper['sha256']==sha256(packed(self.data)).hexdigest()
                  and self.data['format']==1 and self.data['contract']==self.digest,
                  '存档损坏或代码及词表版本不同，已停止写入')
            self.version = sha256(raw).digest()
        self.courses = self.data['courses']
        check(len(self.courses)<=144,'课程超限')
        self.ready = False

    def save(self) -> None:
        """Synchronize then replace, refusing stale writers and existing targets on creation."""
        raw = packed(dict(data=self.data,sha256=sha256(packed(self.data)).hexdigest()))
        check(len(raw)<=LIMIT,'存档达到大小上限')
        fd = os.open(self.path.parent,os.O_DIRECTORY|os.O_RDONLY)
        tmp = None
        try:
            fcntl.flock(fd,fcntl.LOCK_EX)
            if self.version is None:
                check(not os.path.lexists(self.path),'文件已存在，请去掉 --new 继续')
            else:
                check(sha256(read_file(self.path)).digest()==self.version,'已有其他程序提交，请重新打开')
            with tempfile.NamedTemporaryFile(dir=self.path.parent,prefix='.coach-',delete=False) as f:
                tmp = Path(f.name)
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            if self.version is None:
                os.link(tmp,self.path)
                tmp.unlink()
            else:
                os.replace(tmp,self.path)
            tmp = None
            os.fsync(fd)
            self.version = sha256(raw).digest()
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
            os.close(fd)

    def status(self) -> str:
        a,b = self.student.book.constraints()
        check(np.min(a@self.student.p-b,initial=0.)>=-1.e-8,'旧课保护失效')
        paid = sum(bit>=0 for c in self.courses for _,bit in c['answers'])
        return (f'已封存 {len(self.student.book.keys)} 课，收到 {paid} 位点评，'
                f'记忆块 {len(self.student.book.blocks)}，保护行 {len(b)}。')

    def resume(self, ask=input, show=print) -> bool:
        """Replay and, if needed, ask only for the unanswered purchased comparison."""
        check(not self.ready and self.student.key is None,'请从文件重新恢复')
        for i,c in enumerate(self.courses):
            check(c['end'] is not None or i==len(self.courses)-1,'过早中断的记录')
            if not self._teach(i,c,ask,show):
                return False
        self.ready = True
        return True

    def new_course(self, ids: list, ask=input, show=print) -> bool:
        check(self.ready and key_of(ids) not in self.student.book.keys,'此课已封存，可用 review 回访')
        c = dict(ids=ids,answers=[],pending=None,end=None)
        self.courses.append(c)
        self.save()
        self.ready = False
        done = self._teach(len(self.courses)-1,c,ask,show)
        self.ready = done
        return done

    def _teach(self, i: int, row: dict, ask, show) -> bool:
        sealed = row['end'] is not None
        words = key_of(row['ids'])
        query = tuple(self.language[w] for w in words)
        self.student.begin(words)
        used = 0
        histories = []
        for d in play(self.student,words,query,self.data['seed'],i,history_out=histories):
            if not d['buy']:
                if not sealed and used==len(row['answers']) and not row['pending']:
                    show(f"黑棋已落 {coord(d['played'])}，本次未购买，不接收点评。")
                continue
            token = question_id(d)
            if used < len(row['answers']):
                stamp,bit = row['answers'][used]
                check(stamp==token and type(bit) is int and bit in (-1,0,1),'历史判词未对齐')
            else:
                check(not sealed and row['pending'] in (None,token),'待答棋面不一致')
                if not row['pending']:
                    row['pending'] = token
                    self.save()
                show(prompt_text(d))
                while True:
                    reply = ask('您更偏好哪一点？ 1 / 2，s 跳过，q 保存退出 > ').strip().lower()
                    if reply=='q':
                        return False
                    if reply in ('1','2','s'):
                        break
                    show('请输入 1、2、s 或 q。')
                bit = {'1':0,'2':1,'s':-1}[reply]
                row['answers'].append([token,bit])
                row['pending'] = None
                self.save()
            if bit>=0:
                self.student.update(d['delta'],bit)
            used += 1
        check(used==len(row['answers']) and row['pending'] is None and len(histories)==2,'记录不完整')
        self.student.seal()
        digest = sha256(packed(histories)+self.student.p.tobytes()+
                        self.student.book.blocks[-1].tobytes()).hexdigest()
        if sealed:
            check(row['end']==digest,'旧课重放不一致，未改写存档')
        else:
            row['end'] = digest
            self.save()
            n = sum(bit>=0 for _,bit in row['answers'])
            show(f'两盘均已双停，封存第 {i+1} 课。本课有效点评 {n} 次。'+
                 ('未收到反馈，旧课仍可回访，本课仅有平局规则。' if not n else ''))
        return True

    def review(self, number: int, show=print) -> int:
        check(self.ready and 1<=number<=len(self.courses),'请输入已封存课号')
        key = key_of(self.courses[number-1]['ids'])
        query = tuple(self.language[w] for w in key)
        n = 0
        for d in play(self.student,key,query,self.data['seed'],number-1,review=True):
            check(not d['buy'],'回访禁止收费')
            show(prompt_text(d))
            n += 1
        show('回访已双停。本盘只读，不接收点评。')
        return n


def phrases() -> str:
    return '\n'.join([f'{i+1:2d}  时间 {t}    空间 {s}' for i,(t,s) in enumerate(zip(TIME,SPACE))])


def main() -> int:
    p = argparse.ArgumentParser(description='E38 一比特真人指导棋，本机离线保存')
    p.add_argument('--file',type=Path,required=True,help='私有存档路径，父目录须已存在')
    p.add_argument('--new',action='store_true',help='新建，不覆盖已有文件')
    p.add_argument('--seed',type=int,default=38101,help='新建时使用')
    args = p.parse_args()
    try:
        room = Classroom(args.file,new=args.new,seed=args.seed)
        if not room.resume():
            return 0
        print(phrases())
        while True:
            print(room.status())
            cmd = input('new 时间号 空间号 / review 课号 / list / words / q > ').strip().split()
            if cmd==['q']:
                return 0
            if cmd==['list']:
                for i,c in enumerate(room.courses):
                    print(i+1,*key_of(c['ids']))
            elif cmd==['words']:
                print(phrases())
            elif len(cmd)==3 and cmd[0]=='new' and all(v.isdecimal() and len(v)<=2 for v in cmd[1:]):
                ids = list(map(int,cmd[1:]))
                if not all(1<=i<=12 for i in ids):
                    print('选项范围 1 到 12。')
                elif key_of(ids) in room.student.book.keys:
                    print('课程已经封存，请用 list 查看课号，使用 review 回访。')
                elif not room.new_course(ids):
                    return 0
            elif len(cmd)==2 and cmd[0]=='review' and cmd[1].isdecimal() and len(cmd[1])<=3:
                i = int(cmd[1])
                if 1<=i<=len(room.courses):
                    room.review(i)
                else:
                    print('没有该课号，请用 list 查看。')
            else:
                print('例如 new 9 10，或 review 1。')
    except (EOFError,KeyboardInterrupt):
        print('\n已退出，重新打开同一文件可从最近一次提交继续。')
        return 0
    except (OSError,ValueError,TypeError,RuntimeError,ArithmeticError,KeyError,AssertionError) as exc:
        print(f'课堂未继续。{exc}',file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
