"""Single private stream for free-form Chinese instruction, Go tutoring and delayed corrections."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from experiments import inlet40_coach as coach
from experiments import inlet40_words_live as words
from experiments.estuary38_coach import LIMIT, ROOT, check, key_of, packed, read_file
from mqr.studies.inlet40_student import Learner

SCHEMA = 'inlet40-live/1'


def fingerprint() -> str:
    paths = [Path(__file__),Path(coach.__file__),Path(words.__file__),words.ROUTES,
             ROOT/'mqr/studies/inlet40_words.py',ROOT/'mqr/studies/sound39_text.py']
    return sha256(packed([coach.contract(),*[sha256(p.read_bytes()).hexdigest() for p in paths]])).hexdigest()


def direction(query: tuple) -> str:
    return ('当前' if not query[0] else f'{4*query[0]} 手前')+' ／ '+words.AREAS[query[1]]


class Room(coach.Classroom):
    """The tutor sees the reference board. The learner sees only a frozen predicted query."""

    def __init__(self,path: Path,new: bool=False,seed: int=40101,checks: int=4,policy: str='keep'):
        self.path = path.expanduser()
        check(not self.path.resolve().is_relative_to(ROOT),'个人档案请存放在工程外')
        self.version = None
        self.digest = fingerprint()
        if new:
            check(type(checks) is int and 1<=checks<=24 and type(seed) is int and
                  0<=seed<10**8,'检查数或种子越界')
            self.data = dict(format=SCHEMA,contract=self.digest,seed=seed,checks=checks,
                             policy=policy,courses=[])
        else:
            raw = read_file(self.path)
            saved = json.loads(raw)
            self.data = saved['data']
            check(self.data['format']==SCHEMA and self.data['contract']==self.digest and
                  saved['sha256']==sha256(packed(self.data)).hexdigest(),'档案内容或版本不同')
            self.version = sha256(raw).digest()
        self.policy = self.data['policy']
        check(self.policy in ('keep','bank','cap'),'未知的提问策略')
        self.reader = words.prior()
        self.base_paid = self.reader.count
        self.actors = Learner(self.policy),Learner('solo')
        self.courses = self.data['courses']
        self.lessons = []
        self.seen = set()
        self.blind = set()
        self.ready = False
        if new:
            self.save()

    def status(self) -> str:
        return (super().status()+f' 提问策略 {self.policy}。新增语义三选一点评 '
                f'{self.reader.count-self.base_paid} 次，原有 {self.base_paid} 次。')

    def route(self,x: np.ndarray) -> tuple:
        check(x.shape==(2,3,13) and np.isfinite(x).all(),'无效的语义特征')
        return tuple(int(i) for i in np.argmax(x@self.reader.w,axis=1))

    def new_course(self,*args,**kwargs):
        raise ValueError('请先提供一段中文指令，再用 /play 开课')

    def start(self,x: np.ndarray,target: tuple | None=None,ask=input,show=print) -> bool:
        """Freeze the student's query before revealing the optional two-axis teacher reference."""
        check(self.ready,'请先恢复')
        query = self.route(x)
        display = query if target is None else target
        check(len(display)==2 and all(type(v) is int and v in range(3) for v in display),'无效指令')
        # The public coach uses unique display keys. No numeric feature is computed from a key.
        candidates = ([4*display[0]+1+i,4*display[1]+1+j] for i in range(4) for j in range(4))
        ids = next((v for v in candidates if key_of(v) not in self.actors[0].book.keys),None)
        check(ids is not None,'该时空组合的 16 个课堂编号已用完，仍可回访')
        check(len(packed(self.data))+70000<LIMIT,'存档空间不足')
        event = dict(kind='new',task=len(self.lessons),ids=ids,features=x.tolist(),query=list(query),
                     labels=None if target is None else list(target),rows=[],pending=None,end=None)
        self.courses.append(event)
        self.save()
        self.ready = False
        self.ready = self._execute(len(self.courses)-1,event,ask,show)
        return self.ready

    def _set_query(self,event: dict) -> None:
        self.language = dict(zip(key_of(event['ids']),event['query'],strict=True))

    def _old(self,task: int) -> dict:
        # Repeated cue words can have different predicted meanings across lessons.
        event = next(e for e in self.courses if e['kind']=='new' and e['task']==task)
        self._set_query(event)
        return super()._old(task)

    def _execute(self,i: int,event: dict,ask,show) -> bool:
        if event['kind']=='new':
            x = np.array(event['features'],dtype=float)
            check(list(self.route(x))==event['query'],'无法复现语义路由')
            self._set_query(event)
        if not super()._execute(i,event,ask,show):
            return False
        # The teacher reference never becomes the student's query for this course.
        if event['kind']=='new' and event['labels'] is not None:
            for axis,answer in enumerate(event['labels']):
                self.reader.decide(x[axis],True)
                self.reader.pay(answer)
            self.reader.seal()
        return True


def main() -> int:
    p = argparse.ArgumentParser(description='中文多轮指导棋与同题重学对照')
    p.add_argument('--file',required=True,type=Path)
    p.add_argument('--new',action='store_true')
    p.add_argument('--checks',type=int,default=4)
    p.add_argument('--seed',type=int,default=40101)
    p.add_argument('--policy',choices=('keep','cap','bank'),default='keep')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--report',action='store_true')
    args = p.parse_args()
    try:
        check(not (args.new and args.report),'只读报告无需 --new')
        room = Room(args.file,args.new,args.seed,args.checks,args.policy)
        if args.report:
            print(coach.report(room.data))
            given = [c for c in room.courses if c.get('labels') is not None]
            print('已提交语义标签数',2*len(given),'已用于后续学习',2*sum(c['end'] is not None for c in given))
            return 0
        if not room.resume():
            return 0
        session = None
        encoder = None
        print('输入中文，可分行改口。/play 按模型理解开课，/play 4 十字 另给两项课后语义点评。')
        print('时间可填 0、4、8，范围可填 本点、十字、斜邻。/clear 清空草稿，/audit 1 回访，/q 退出。')
        print('棋题输入 1 或 2，s 跳过，q 暂停。课内落子后再点评，盲评不教学。')
        print(room.status())
        while True:
            line = input('> ').strip()
            if not line:
                continue
            cmd = line.split()
            if line=='/q':
                return 0
            if line=='/clear':
                session = None
            elif line=='/report':
                print(coach.report(room.data))
            elif cmd[0]=='/audit':
                if len(cmd)!=2 or not cmd[1].isdecimal() or not 1<=int(cmd[1])<=len(room.lessons):
                    print('请输入已完成的课号')
                    continue
                if not room.review(int(cmd[1])):
                    return 0
            elif cmd[0]=='/play':
                if session is None or session.current is None:
                    print('请先输入中文指导')
                    continue
                target = None
                if len(cmd)==3 and cmd[1] in ('0','4','8') and cmd[2] in words.AREAS:
                    target = (int(cmd[1])//4,words.AREAS.index(cmd[2]))
                elif len(cmd)!=1:
                    print('可用 /play 或 /play 8 斜邻')
                    continue
                if not room.start(session.current,target):
                    return 0
                print(room.status())
                session = None
            elif line.startswith('/'):
                print('可使用 /play、/audit、/report、/clear 或 /q')
            else:
                if session is None:
                    if encoder is None:
                        encoder = words.local_encoder(args.device)
                    session = words.Session(encoder,room.reader)
                try:
                    print('学生理解为',direction(session.say(line)))
                except ValueError as exc:
                    print(exc)
    except (KeyboardInterrupt,EOFError):
        print('课堂已暂停。尚未开课的草稿不保存。')
        return 0
    except (OSError,ValueError,KeyError,TypeError,IndexError,AssertionError,RuntimeError,ArithmeticError) as exc:
        print(f'停止操作。{exc}',file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
