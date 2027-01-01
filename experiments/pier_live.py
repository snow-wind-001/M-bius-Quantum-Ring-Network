"""E35 private classroom. Only the human teacher supplies labels."""

from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
from tempfile import NamedTemporaryFile
from threading import Lock
from time import perf_counter_ns, time_ns

from experiments import keel_live
from experiments.prism_classroom import Live
from mqr.studies.pier_live import Tutor, room

HOME = room.ROOT/'.external/pier_sessions'
HTML = room.ROOT/'experiments/pier_live.html'
FORMAT = 'E35-paired-v1'


def session_path(name: str) -> Path:
    if not re.fullmatch('[A-Za-z0-9_-]{1,32}',name):
        raise ValueError('档案名只能使用 1 到 32 位字母、数字、下划线或连字符')
    return HOME/(name+'.e35')


def read_image(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError('请选择本机独立存档文件')
    raw = path.read_bytes()
    if len(raw)<32 or sha256(raw[32:]).digest()!=raw[:32]:
        raise ValueError('文件损坏')
    stored = json.loads(raw[32:])
    if stored.get('format')!=FORMAT:
        raise ValueError('不是本轮课堂存档')
    return stored


def effective(events: list) -> list:
    """Replace the last mark before any later exposure, preserving original receipts."""
    answer = []
    for e in events:
        if e['op']=='correct':
            if not answer or answer[-1]['op']!='mark' or answer[-1].get('fixed'):
                raise ValueError('仅可更正刚才的判词一次')
            answer[-1] = {**answer[-1],'correct':not answer[-1]['correct'],'fixed':True}
        else:
            answer.append(e)
    return answer


class Journal:
    """Atomic append-only logical events. Training and assessment use separate arrays."""

    def __init__(self, path: Path, seed: int | None, lookup, policy: str = 'aim',
                 tests: int = 8, factory=None):
        self.path,self.lookup,self.policy,self.tests,self.factory = path,lookup,policy,tests,factory
        self.gate = Lock()
        self.records = []
        self.seed = secrets.randbits(128) if seed is None else seed
        self.waiting_since = None
        if path.is_symlink():
            raise ValueError('不能写入链接文件')
        if path.exists():
            stored = read_image(path)
            if policy!=stored['policy'] or tests!=stored['tests']:
                raise ValueError('已有档案的策略或考题数不符，请使用原设置')
            self.seed = stored['seed']
            self.records = sorted(stored['training']+stored['evaluation'],key=lambda v:v['id'])
            self.tutor = self.replay(self.records)
            if self.pack(self.tutor,self.records)!=path.read_bytes():
                raise ValueError('本机版本无法重放原始提交')
        else:
            self.tutor = Tutor(self.seed,policy,tests,factory)
        self.version = self.pack(self.tutor,self.records)[:32].hex()

    @classmethod
    def offline(cls, path: Path, factory=None) -> Journal:
        meta = read_image(path)
        return cls(path,None,None,meta['policy'],meta['tests'],factory)

    def replay(self, events: list) -> Tutor:
        for i,e in enumerate(events):
            if e['id']!=i or e['stream'] not in ('training','evaluation'):
                raise ValueError('记录编号或分区有误')
            if e['op']=='correct' and (not i or events[i-1]['op']!='mark'
                                       or e['stream']!=events[i-1]['stream']):
                raise ValueError('更正与原判词不符')
        tutor = Tutor(self.seed,self.policy,self.tests,self.factory)
        for e in effective(events):
            if e['stream']!=('evaluation' if tutor.phase=='exam' else 'training'):
                raise ValueError('教学和盲测分区不符')
            tutor.apply(e)
            if e['course']!=tutor.counter:
                raise ValueError('课程编号不符')
        return tutor

    def pack(self, tutor: Tutor, records: list) -> bytes:
        groups = {name:[v for v in records if v['stream']==name]
                  for name in ('training','evaluation')}
        body = keel_live.canonical(dict(format=FORMAT,seed=self.seed,policy=self.policy,
                                       tests=self.tests,state=tutor.view(),**groups))
        return sha256(body).digest()+body

    def view(self) -> dict:
        return deepcopy(dict(**self.tutor.view(),version=self.version,
                             correctable=bool(self.records and self.records[-1]['op']=='mark')))

    def write(self, data: bytes) -> None:
        directory = os.open(self.path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            fcntl.flock(directory,fcntl.LOCK_EX)
            if self.path.is_symlink() or (self.records and not self.path.exists()) or (
                    self.path.exists() and self.path.read_bytes()!=self.pack(self.tutor,self.records)):
                raise ValueError('另一进程已更新或移动档案，请重新打开')
            with NamedTemporaryFile(dir=self.path.parent,delete=False) as f:
                temp = Path(f.name)
                try:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(temp,self.path)
                    os.fsync(directory)
                finally:
                    temp.unlink(missing_ok=True)
        finally:
            os.close(directory)

    def handle(self, payload: dict) -> dict:
        with self.gate:
            if self.lookup is None:
                raise ValueError('离线复算不可新增记录')
            if not isinstance(payload,dict) or payload.get('version')!=self.version:
                raise ValueError('页面落后于已提交记录，请刷新')
            op = payload.get('op')
            fields = {'begin':{'text'},'mark':{'correct'}}.get(op,set()) if type(op) is str else set()
            if type(op) is not str or set(payload)!={'op','version',*fields}:
                raise ValueError('请求字段有误')
            stream = 'evaluation' if self.tutor.phase=='exam' else 'training'
            stamp = time_ns()
            began = perf_counter_ns()
            e = dict(id=len(self.records),stream=stream,started_ns=stamp,op=op)
            for key in fields:
                e[key] = deepcopy(payload[key])
            items = self.records+[e]
            if op=='correct':
                e['course'] = self.tutor.counter
                new = self.replay(items)
            else:
                new = deepcopy(self.tutor)
                new.apply(e,self.lookup)
                e['course'] = new.counter
            e['process_ns'] = perf_counter_ns()-began
            if op in ('mark','skip'):
                # Do not fabricate a monotonic duration across a process restart.
                e['wait_ns'] = None if self.waiting_since is None else began-self.waiting_since
                e['wall_wait_ns'] = stamp-self.records[-1]['ready_ns']
            e['ready_ns'] = time_ns()
            raw = self.pack(new,items)
            self.write(raw)
            self.tutor,self.records,self.version = new,items,raw[:32].hex()
            self.waiting_since = perf_counter_ns() if new.question is not None else None
            return self.view()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--name',default='personal')
    p.add_argument('--port',type=int,default=8835)
    p.add_argument('--policy',choices=('aim','spread','floor','watch'),default='aim')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--tests',type=int,default=8)
    args = p.parse_args()
    if not 1024<=args.port<=65535:
        p.error('请选择普通本机端口')
    path = session_path(args.name)
    HOME.mkdir(parents=True,exist_ok=True,mode=0o700)
    if HOME.is_symlink():
        p.error('存档目录不可为符号链接')
    source = Live(args.device)
    try:
        service = Journal(path,None,source,args.policy,args.tests)
        keel_live.HTML = HTML
        keel_live.serve(service,args.port)
    except KeyboardInterrupt:
        print('课堂已停止，已提交的记录保留在本机。')
    finally:
        source.close()


if __name__=='__main__':
    main()
