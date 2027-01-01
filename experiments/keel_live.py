"""Local, human-operated Go preference tutor. No remote service or automatic labels."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np

from experiments.keel_play import ROOT, language, menu
from experiments.keel_qwen import CACHE, Language
from mqr.go import GoBoard
from mqr.studies.keel_agent import LanguageRow
from mqr.studies.keel_review import Reviewer

HTML = ROOT/'experiments/keel_tutor.html'
HOME = ROOT/'.external/keel_sessions'


def canonical(obj: object) -> bytes:
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()


class FrontEnd:
    def __init__(self, device: str):
        self.device = device
        self.model = None
        self.library = language() if CACHE.exists() else {}

    def __call__(self, text: str) -> LanguageRow:
        if text in self.library:
            return self.library[text]
        if self.model is None:
            self.model = Language(self.device)
        score,vec = self.model.encode([text,'Place a stone.'])
        return LanguageRow.build(score[0],vec[0]-vec[1])


class Tutor:
    """One local user. Only text and a nickname reach the learner, never the user's target."""
    def __init__(self, seed: int):
        self.seed = seed
        self.bank = {}
        self.model = Reviewer(self.bank.__getitem__,seed%4)
        self.number = 0
        self.round = 0
        self.verdicts = self.passes = 0
        self.previous = None
        self.latest = None
        self.board = GoBoard(10)
        self.opening()

    def opening(self) -> None:
        self.model.clear_board()
        self.round = 0
        self.previous = None
        self.board = GoBoard(10)
        for j in range(8):
            p = menu(self.board,self.rng(j),1)[0]
            self.board.play(p)
            self.model.observe(p)

    def rng(self, t: int) -> random.Random:
        return random.Random((self.seed<<48)+self.number*1000+t)

    def state(self) -> dict:
        a = self.model
        return dict(game=self.number+1,turn=self.round,history=self.board.move_history,
                    stones=self.board.board,pending=a.pending is not None,last=self.previous,
                    total=a.moves+int(a.pending is not None),paid=a.paid,correct=self.verdicts,
                    skips=self.passes,latest=self.latest,capacity=len(a.delay.rows),
                    signals=sorted(a.lags),phrases=len(a.sides),switches=a.switches,
                    anchors=len(a.adapter.basis),score=self.board.score()['margin_black']
                    if self.board.game_over else None)

    def apply(self, command: dict, lookup=None) -> dict:
        op = command['op']
        a = self.model
        if op=='play':
            if a.pending is not None or self.board.game_over:
                raise ValueError('请先完成当前判词或开新局')
            text,signal = command['text'],command['signal']
            if (not isinstance(text,str) or not isinstance(signal,str) or
                    not 1<=len(text.strip())<=300 or not 1<=len(signal.strip())<=32):
                raise ValueError('请填写短指令和信号词')
            text,signal = text.strip(),signal.strip()
            if text not in self.bank:
                if lookup is None:
                    s,x = command['encoding']
                    x = np.asarray(x,float)
                    if x.shape!=(32,) or not np.isfinite(s) or not abs(np.linalg.norm(x)-1)<1.e-6:
                        raise ValueError('Invalid saved text')
                    self.bank[text] = LanguageRow(s,x)
                else:
                    entry = lookup(text)
                    self.bank[text] = entry
                    command['encoding'] = [entry.logit,entry.vector.tolist()]
            offset = 10+2*self.round
            pair = tuple(menu(self.board,self.rng(offset),2))
            offer = a.offer(text,signal,pair)
            move = pair[offer.choice]
            before = self.board.move_history[-8:]
            stones = list(self.board.board)
            self.board.play(move)
            reply = menu(self.board,self.rng(offset+1),1)[0]
            self.board.play(reply)
            a.observe(move)
            a.observe(reply)
            self.round += 1
            self.previous = dict(text=text,signal=signal,move=move,white=reply,history=before,
                                 stones=stones,pair=pair,reason=offer.reason,verdict=None)
            if self.round==32:
                self.board.play(100)
                self.board.play(100)
            if not offer.buy:
                self.latest = a.settle(None)
            else:
                self.latest = 'await'
        elif op in ('mark','skip'):
            if a.pending is None:
                raise ValueError('无需反馈或已经结算')
            if op=='skip':
                a.decline()
                self.latest = 'skipped'
                self.passes += 1
            else:
                self.latest = a.settle(command['correct'])
                self.verdicts += int(command['correct'])
                self.previous['verdict'] = command['correct']
        elif op=='next':
            if not self.board.game_over or a.pending is not None:
                raise ValueError('请先完成本局')
            self.number += 1
            self.latest = 'new'
            self.opening()
        else:
            raise ValueError('操作无效')
        return self.state()


class Archive:
    """Replay committed events on restart. Atomic local image, including pending reviews."""
    def __init__(self, path: Path, seed: int, lookup):
        self.path,self.lookup,self.gate = path,lookup,Lock()
        self.records = []
        self.seed = seed
        self.tutor = Tutor(seed)
        if path.is_symlink():
            raise ValueError('Refusing a linked file')
        if path.exists():
            data = path.read_bytes()
            if data[:32]!=sha256(data[32:]).digest():
                raise ValueError('Damaged ledger')
            obj = json.loads(data[32:])
            self.seed = obj['seed']
            self.records = obj['records']
            self.tutor = self.replay(self.records)
            if self.pack(self.tutor,self.records)!=data:
                raise ValueError('Incompatible replay')
            self.version = data[:32].hex()
        else:
            self.version = self.pack(self.tutor,[])[:32].hex()

    def replay(self, records: list) -> Tutor:
        # Keep the original receipt in the journal. A correction is allowed only
        # before another action and replaces the verdict, not the action.
        final = []
        for command in records:
            if command['op']=='correct':
                if not final or final[-1]['op']!='mark':
                    raise ValueError('没有可更正的上一条判词')
                final[-1] = dict(op='mark',correct=not final[-1]['correct'])
            else:
                final.append(command)
        tutor = Tutor(self.seed)
        for command in final:
            tutor.apply(command)
        return tutor

    def pack(self, tutor: Tutor, records: list) -> bytes:
        body = canonical(dict(version=2,seed=self.seed,records=records,last=tutor.state()))
        return sha256(body).digest()+body

    def view(self) -> dict:
        return dict(**self.tutor.state(),version=self.version)

    def handle(self, payload: dict) -> dict:
        with self.gate:
            if not isinstance(payload,dict) or payload.get('version')!=self.version:
                raise ValueError('记录已更新，请刷新后确认')
            if (self.records and not self.path.exists()) or self.path.is_symlink() or (self.path.exists() and
                    self.path.read_bytes()!=self.pack(self.tutor,self.records)):
                raise ValueError('存档已被更改，停止写入')
            event = {k:v for k,v in payload.items() if k in ('op','correct','text','signal')}
            records = self.records+[event]
            if event['op']=='correct':
                new = self.replay(records)
            else:
                new = deepcopy(self.tutor)
                # Bind to the cloned representation bank, not the deployed student.
                new.model.semantic = new.bank.__getitem__
                new.apply(event,self.lookup)
            data = self.pack(new,records)
            with NamedTemporaryFile(dir=self.path.parent,delete=False) as f:
                temp = Path(f.name)
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.replace(temp,self.path)
            finally:
                temp.unlink(missing_ok=True)
            self.tutor,self.records,self.version = new,records,data[:32].hex()
            return self.view()


def serve(service: Archive, port: int) -> None:
    host = f'127.0.0.1:{port}'

    class Handler(BaseHTTPRequestHandler):
        def send(self, code: int, data: bytes, kind: str = 'application/json') -> None:
            self.send_response(code)
            self.send_header('Content-Type',kind+'; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',
                             "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get('Host')!=host:
                return self.send(403,b'{}')
            if self.path=='/':
                return self.send(200,HTML.read_bytes(),'text/html')
            if self.path=='/state':
                with service.gate:
                    return self.send(200,canonical(service.view()))
            return self.send(404,b'{}')

        def do_POST(self):
            if (self.path!='/act' or self.headers.get('Host')!=host
                    or self.headers.get('Origin')!='http://'+host
                    or self.headers.get('Content-Type')!='application/json'):
                return self.send(403,b'{}')
            try:
                n = int(self.headers.get('Content-Length','0'))
                if not 0<n<=8192:
                    raise ValueError('输入过长')
                answer = service.handle(json.loads(self.rfile.read(n)))
            except (ValueError,KeyError,TypeError) as e:
                return self.send(400,canonical(dict(error=str(e))))
            except (OSError,RuntimeError):
                return self.send(500,canonical(dict(error='无法加载模型或写入存档，请检查本机环境')))
            self.send(200,canonical(answer))

    with ThreadingHTTPServer(('127.0.0.1',port),Handler) as httpd:
        print('http://'+host,flush=True)
        httpd.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--name',default='personal')
    p.add_argument('--port',type=int,default=8816)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args = p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]{1,48}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid session or port')
    HOME.mkdir(parents=True,exist_ok=True)
    session = Archive(HOME/(args.name+'.e16'),16072,FrontEnd(args.device))
    try:
        serve(session,args.port)
    except KeyboardInterrupt:
        print('教学室已关闭，记录保留在本机。')


if __name__=='__main__':
    main()
