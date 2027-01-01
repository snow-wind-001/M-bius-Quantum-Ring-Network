"""Local-only multi-turn coaching. Optional private checkpoint of sealed statistics."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Callable

import numpy as np

from experiments.inlet40_words import teaching
from experiments.estuary38_coach import Classroom, check, packed, read_file
from experiments.inlet40_words_data import ROUTES, ROOT, digest
from experiments.inlet40_words_encode import WEIGHTS, load
from mqr.studies.inlet40_words import Reader, turns, views

AREAS = ('本点','十字','斜邻')


def prior() -> Reader:
    """Recover all statistics and guards, not just the exported inference vector."""
    scores = load()
    student = Reader()
    for group in teaching():
        for word,replies in group:
            x,_,_ = views(word,scores)
            for a,answer in enumerate(replies):
                if answer is not None:
                    student.decide(x[a],True)
                    student.pay(answer)
        student.seal()
    export = json.loads(ROUTES.read_bytes())
    np.testing.assert_allclose(student.w,export['weight'],rtol=0.,atol=1.e-12)
    return student


def local_encoder(device: str) -> Callable[[str],np.ndarray]:
    """Load exactly one frozen local Qwen instance, then reuse it across turns."""
    from experiments.berth_text import encode
    from experiments.bridge_minicpm import sha256
    from experiments.loom_encode import DEFAULT_MODEL, Encoder, torch

    if sha256(DEFAULT_MODEL/'model.safetensors')!=WEIGHTS:
        raise ValueError('Local Qwen checkpoint mismatch')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    encoder = Encoder(device)
    return lambda s: np.stack([encode(encoder,a,s) for a in range(2)])


class Session:
    """One user, multiple independent utterance groups, two writable semantic axes."""

    def __init__(self, encoder: Callable[[str],np.ndarray], reader: Reader):
        self.encoder = encoder
        self.reader = reader
        self.paid = [0,0]
        self.dialog = []
        self.cache = {}
        self.current = None
        self.settled = set()

    def say(self, line: str) -> tuple[int,int]:
        additions = turns(line)
        new = self.dialog+additions
        word = '。'.join(new)+'。'
        if len(word)>512 or len(new)>24:
            raise ValueError('每组不超过 512 字和 24 句。请先输入 /next 另开一组。')
        cache = self.cache.copy()
        for sentence in additions:
            if sentence not in cache:
                cache[sentence] = self.encoder(sentence)
        x,_,_ = views(word,{**cache,word:self.encoder(word)})
        self.dialog,self.cache,self.current = new,cache,x
        self.settled.clear()
        return tuple(int(v) for v in (x@self.reader.w).argmax(-1))

    def teach(self, axis: int, answer: int) -> dict:
        """Only a field explicitly corrected after prediction enters the private update."""
        if self.current is None or axis in self.settled:
            raise ValueError('请先给出一条新指令。同一预测的每个分量只可点评一次。')
        if type(axis) is not int or axis not in (0,1) or type(answer) is not int or answer not in range(3):
            raise ValueError('未知维度或回答。')
        self.reader.decide(self.current[axis],True)
        step = self.reader.pay(answer)
        self.paid[axis] += 1
        self.settled.add(axis)
        return step

    def seal(self) -> None:
        self.reader.seal()
        self.dialog.clear()
        self.cache.clear()
        self.current = None
        self.settled.clear()


class LocalState:
    """Save only closed lessons, including optimizer statistics and all protected rows."""

    def __init__(self, path: Path, session: Session, new: bool=False):
        self.path = path.expanduser()
        self.version = None
        self.session = session
        self.fingerprint = digest(Path(__file__))+digest(ROUTES)
        check(ROOT.resolve() not in self.path.resolve().parents,'请选择仓库以外的私有存档路径。')
        if new:
            self.commit()
            return
        raw = read_file(self.path)
        archive = json.loads(raw)
        data = archive['data']
        check(archive['sha256']==sha256(packed(data)).hexdigest() and
              data['format']=='inlet40_words_v1' and data['contract']==self.fingerprint,
              '版本或校验不符。')
        reader = session.reader
        paid = data['paid']
        check(type(paid) is list and len(paid)==2 and all(type(n) is int and n>=0 for n in paid),
              '点评数异常。')
        def matrix(v, shape):
            a = np.asarray(v,dtype=float)
            check(a.shape==shape and np.isfinite(a).all(),'读出矩阵异常。')
            return a
        h,w,b = (matrix(data[k],shape) for k,shape in (('h',(13,13)),('w',(13,)),('b',(13,))))
        check(np.allclose(h,h.T) and np.linalg.eigvalsh(h-reader.h).min()>-1.e-8,'累计矩阵异常。')
        anchors = [(matrix(z,(2,13)),matrix(floor,(2,))) for z,floor in data['anchors']]
        check(len(reader.anchors)<=len(anchors)<=len(reader.anchors)+sum(paid) and
              all((m>0.).all() and (z@w>=m-1.e-9).all() for z,m in anchors),'旧课保护失效。')
        for k,(z,m) in enumerate(reader.anchors):
            check(np.array_equal(anchors[k][0],z) and np.array_equal(anchors[k][1],m),
                  '启动锚点不匹配。')
        session.paid = paid.copy()
        reader.h,reader.w,reader.b,reader.anchors = h,w,b,anchors
        reader.count += sum(paid)
        self.version = sha256(raw).digest()

    def commit(self) -> None:
        reader = self.session.reader
        check(not self.session.dialog and not reader.queue and reader.pending is None,
              '请先封存本组。')
        self.data = dict(format='inlet40_words_v1',contract=self.fingerprint,
                         paid=self.session.paid.copy(),h=reader.h.tolist(),w=reader.w.tolist(),
                         b=reader.b.tolist(),anchors=[[z.tolist(),m.tolist()] for z,m in reader.anchors])
        Classroom.save(self)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--state',type=Path,help='External private file for sealed numeric data')
    parser.add_argument('--new',action='store_true',help='Create a fresh file, never overwrite')
    args = parser.parse_args()
    if args.new and args.state is None:
        parser.error('--new requires --state')
    session = Session(local_encoder(args.device),prior())
    state = LocalState(args.state,session,args.new) if args.state is not None else None
    print('输入中文指令，可在下一行继续改口。时间是当前或四、八手前，区域是本点、十字或斜邻。')
    print('可选点评 /time 0、4、8 或 /area 本点、十字、斜邻。/next 封存本课并清空对话。')
    if state is None:
        print('本次新增学习只在内存中，/quit 退出后丢弃。')
    else:
        print('仅 /next 保存数值与保护约束。未封存的本组在 /quit 后丢弃。已有新增点评',session.paid)
    while True:
        try:
            line = input('> ').strip()
        except EOFError:
            break
        if line=='/quit':
            break
        try:
            if line=='/next':
                session.seal()
                if state is not None:
                    try:
                        state.commit()
                    except (OSError,ValueError) as exc:
                        raise SystemExit(f'数值存档失败，未确认提交。{exc}') from exc
                print('已封存，保留约束',len(session.reader.anchors),'条。')
            elif line.startswith('/time ') or line.startswith('/area '):
                cmd,arg = line.split(maxsplit=1)
                axis = int(cmd=='/area')
                allowed = AREAS if axis else ('0','4','8')
                if arg not in allowed:
                    raise ValueError('请只指定一个有效的时刻或区域。')
                step = session.teach(axis,allowed.index(arg))
                print('更新步长 %.6f，累计新增时间、区域点评各 %d、%d 条。'%
                      (step['step'],*session.paid))
            elif line.startswith('/'):
                print('支持 /time、/area、/next、/quit。')
            else:
                t,a = session.say(line)
                print(('当前' if t==0 else f'{4*t} 手前')+'，'+AREAS[a]+'。')
        except ValueError as err:
            print(err)


if __name__=='__main__':
    main()
