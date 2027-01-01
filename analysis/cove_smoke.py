"""Integration smoke test. Use a temporary, scripted teacher and never open personal sessions."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory

from analysis.pier_live_report import report
from experiments.cove_live import Journal, Source as Live
from experiments.pier_rules import verdict, q
from mqr.studies.pier_live import private_course

OUT = q.OUT/'cove_smoke.json'


def main() -> None:
    source = Live('cuda')
    seed = next(i for i in range(35500,35600) if private_course(i,0)!=private_course(i,1))
    with TemporaryDirectory() as directory:
        path = Path(directory)/'integration.e36'
        try:
            j = Journal(path,seed,source,tests=4)
            def send(op,**fields):
                return j.handle(dict(op=op,version=j.version,**fields))
            for n in (0,1):
                text = ['刚刚连成的黑色棋串接着几个不同的空交叉点',
                        ['上回白棋放子的地方','查四手以前的落子地址'][n]]
                send('begin',text=text)
                assert source.encoder is not None
                for k in range(32):
                    status = send('ask')
                    if status['pending']:
                        label = verdict(status['last'],0,2*n,1,-1)
                        if k==0:
                            send('mark',correct=not label)
                            send('correct')
                        elif not j.view()['skips']:
                            send('skip')
                        else:
                            send('mark',correct=label)
                assert j.view()['games']==2
                send('seal')
                for _ in range(4):
                    status = send('test')
                    send('mark',correct=verdict(status['last'],0,2*n,1,-1))
                send('finish')
                j = Journal(path,None,source,tests=4)
            r = Journal.offline(path)
            assert report(j)==report(r)
            d = report(r)['all']
            assert (d['finished'],d['actions'],d['train_corrected'],d['skipped'],d['exam_scored'])==(2,64,2,2,8)
            result = dict(seed=seed,model=sum(p.numel() for p in source.encoder.model.parameters()),
                          channels=list(j.tutor.channels.values()),scripted=True,
                          replayed=True,**{k:d[k] for k in ('actions','train_corrected','skipped',
                                                        'exam_scored','paid','finished')})
            print(result)
            if OUT.exists():
                assert result==json.loads(OUT.read_text())
            else:
                with OUT.open('x') as f:
                    json.dump(result,f,indent=2)
        finally:
            source.close()


if __name__=='__main__':
    main()
