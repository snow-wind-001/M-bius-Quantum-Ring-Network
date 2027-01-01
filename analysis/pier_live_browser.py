"""Run one complete, ephemeral localhost classroom with fake language and opponent only."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SERVER = """
from pathlib import Path
import sys
from experiments.pier_live import Journal, keel_live, HTML
from test_pier_live import Fake
service = Journal(Path(sys.argv[1])/'pier_live_demo.e35',35110,Fake(),tests=2)
keel_live.HTML = HTML
keel_live.serve(service,int(sys.argv[2]))
"""


def check(url: str, directory: str) -> None:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True,args=['--disable-gpu'])
        page = browser.new_page(viewport={'width':1250,'height':850})
        errors = []
        page.on('pageerror',lambda err: errors.append(str(err)))
        page.set_default_timeout(15000)
        page.goto(url)
        def ready():
            page.wait_for_function("() => !document.querySelector('#open').disabled && "
                                   "document.querySelector('#status').textContent.includes('已保存')")
        def click(btn):
            page.locator(btn).click()
            ready()
        def state():
            value = page.request.get(url+'/state').json()
            assert not {'seed','controller','arm','policy','score','hits','evaluation'}&set(value)
            if value['pending']:
                assert set(value['last'])=={'probe','board','history'}
            return value
        ready()
        assert page.request.get(url+'/evaluation').status==404
        assert page.request.get(url+'/archive').status==404
        assert page.request.post(url+'/act',data={'op':'skip'}).status==403
        page.locator('#boardText').fill('希望有更多气')
        page.locator('#timeText').fill('靠近八手前的落点')
        click('#open')
        initial = state()
        assert initial['pending'] and initial['total']==1
        assert page.locator('#board circle').count()>=7
        page.locator('[data-lag="8"]').click()
        assert '8 手前' in page.locator('#history').inner_text()
        page.screenshot(path=directory+'/pier_live_play.png',full_page=True)
        page.set_viewport_size({'width':375,'height':820})
        page.reload()
        ready()
        assert initial==state()
        assert page.evaluate('document.body.scrollWidth<=window.innerWidth')
        page.screenshot(path=directory+'/pier_live_mobile.png',full_page=True)
        click('#a')
        click('#correct')
        assert state()['paid']==1
        click('#next')
        click('#skip')
        assert state()['skips']==1
        page.set_viewport_size({'width':1250,'height':850})
        for i in range(80):
            s = state()
            if s['phase']=='exam':
                break
            click(('#a' if i%4 else '#b') if s['pending'] else '#next')
        s = state()
        assert s['phase']=='exam' and s['games']==2 and s['total']==32
        assert s['issued']==1 and s['pending']
        click('#b')
        click('#correct')
        click('#next')
        click('#skip')
        click('#next')
        end = state()
        assert end['closed']==1 and end['phase']=='idle'
        assert end['scored']==1 and end['declined']==1 and end['paid']==s['paid']
        assert not errors, errors
        browser.close()
        print('Fake classroom passed. Training actions',end['total'],'labels',end['paid'],
              'test labels',end['scored'],'training/test skips',end['skips'],end['declined'])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--python',default=sys.executable,help='Interpreter for the fake tutor')
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',0))
            port = probe.getsockname()[1]
        env = dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        worker = subprocess.Popen([args.python,'-B','-c',SERVER,tmp,str(port)],cwd=ROOT,env=env,
                                  text=True,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        try:
            url = worker.stdout.readline().strip()
            if url!='http://127.0.0.1:'+str(port):
                raise RuntimeError('Fake classroom could not start')
            check(url,tmp)
        finally:
            worker.terminate()
            try:
                worker.wait(timeout=8)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


if __name__=='__main__':
    main()
