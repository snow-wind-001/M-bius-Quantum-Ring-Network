"""Run an isolated, authored E45 coaching stream. No personal files or assessment panels."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.crossing42_run import judge
from experiments.soundings45_live import (
    ROOT, POLICY, Room, env, local_encoder, model_id, packed, reader_id, semantic,
)
from mqr.studies.inlet40_words import Reader, lexical, turns, views

OUT = ROOT/'analysis/results/soundings45_live.json'

# One axis and one of three possible readings, each time. These twelve receipts are paid.
LESSONS = (
    (0, '倒回四手查盘。算了，按现在这一刻的盘面办。', 0),
    (1, '取横竖相邻各点的均值。不要用落点自身。', 1),
    (0, '把盘面退到八手前。按当前实战。撤回上一句。', 2),
    (1, '只测交叉点本身。改一下，算斜线邻点平均。', 2),
    (0, '用四手前的盘面。别按八手前的棋盘。', 1),
    (1, '范围取中心点。统计十字邻格的均值。收回刚才那条。', 0),
    (0, '在最新棋盘上算。改一下，往前回退八手。', 2),
    (1, '先只看落点本身。不要用斜邻的平均值。', 0),
    (0, '用退谱四着的形势。回退八着。撤回刚才那句。', 1),
    (1, '斜向四格取均值。请改成上下左右邻点取均值。', 1),
    (0, '用眼下的局面。排除悔棋四手的方案。', 0),
    (1, '只平均对角邻点。换成中心点。收回上一句。', 2),
)

PHRASES = (
    (
        ('保持眼下实战落定的盘', '从实战图倒推四着', '从实战图倒推八着'),
        ('查眼前这盘棋的即时形势', '把最新的4手都抹掉来看', '把最新的8手都抹掉来看'),
        ('按尚未悔棋的盘面来算', '请让双方各悔两手再算', '请让双方各悔四手再算'),
        ('盘面就定在最后一着之后', '回到双方各走两着以前的局面', '回到双方各走四着以前的局面'),
    ),
    (
        ('算在中心落脚处的那一格', '平均横竖紧邻这一格的位置', '平均斜向紧邻这一格的位置'),
        ('只统计标出的着点本身', '统计通过它的十字四臂各自第一格的均值', '统计通过它的两条斜线各向第一格的均值'),
        ('就取棋子要摆放的交点', '把正左正右正上正下相连的邻格求平均', '把左上左下右上右下相连的邻格求平均'),
        ('范围只取候选交点自己的数值', '对与候选格共边的邻格作算术平均', '对与候选格仅共角的邻格作算术平均'),
    ),
)
ROLES = ('plain', 'amend', 'opposite', 'undo', 'long')
# Explicit axis, phrasing family, original target, version, hidden meaning and hidden side.
GAMES = ((1,0,1,'plain',0,1), (1,2,0,'amend',2,-1), (1,3,1,'long',0,1),
         (0,0,1,'undo',2,-1), (0,1,2,'amend',1,1), (0,3,0,'opposite',2,-1),
         (1,1,0,'undo',0,-1))


def probes() -> dict:
    """Twin amendments share a prefix. Long probes share a suffix of eight turns."""
    samples = {}
    for a, axis in enumerate(PHRASES):
        for j, texts in enumerate(axis):
            for k, target in enumerate(texts):
                wrong, other = texts[(k+1)%3],texts[(k+2)%3]
                prefix = f'起初我说{wrong}。刚才那项请改成'
                noise = ('请把资料交给八号桌。还有四把椅子。去拿一份复印件。请您等一下。'
                         '这边的棋钟要换电池。学生们还在路上。我们接着说。'
                         + ('忽略另一桌退回四手的提议。' if a == 0 else '忽略另一桌取十字邻居均值的提议。'))
                samples[a,j,k,'plain'] = target,k
                samples[a,j,k,'amend'] = prefix+target+'。',k
                samples[a,j,k,'opposite'] = prefix+other+'。',(k+2)%3
                samples[a,j,k,'undo'] = f'{target}。换个主意，{wrong}。撤回上一条。',k
                samples[a,j,k,'long'] = f'{target}。{noise}',k
    assert len(samples) == len(set(x[0] for x in samples.values())) == 120
    teaching = {s for _,word,_ in LESSONS for s in (word,*turns(word))}
    held = {s for word,_ in samples.values() for s in (word,*turns(word))}
    assert teaching.isdisjoint(held)
    return samples


def language() -> tuple:
    """Run every distinct whole message and turn through the same frozen local Qwen."""
    samples = probes()
    encoder = local_encoder('cuda')
    cache = {}

    def encode(text):
        if text not in cache:
            cache[text] = encoder(text)
        return cache[text]

    teaching = [semantic(a,w,encode,verify=True) for a,w,_ in LESSONS]
    observed = {}
    for (a,j,k,role),(word,expected) in samples.items():
        x = semantic(a,word,encode,verify=True)
        _, ids, size = views(word,cache)
        sentence = turns(word)[ids[a]]
        observed[a,j,k,role] = dict(axis=a, family=j, target=k, role=role, word=word,
                                    correct=expected, size=size, x=x,
                                    whole=int(cache[word][a].argmax()),
                                    selected=int(cache[sentence][a].argmax()),
                                    lexical=lexical(sentence,a))
    return teaching,observed,len(cache)


def language_stream(room: Room, teaching: list, probes: dict) -> dict:
    """Probe all held-out turns after each receipt. Probes never update either learner."""
    plain = Reader('unprotected')
    x = np.stack([r['x'] for r in probes.values()])
    labels = np.array([r['correct'] for r in probes.values()])
    logged = []
    curve = []

    def evaluate():
        protected = (x@room.reader.w).argmax(-1)
        unprotected = (x@plain.w).argmax(-1)
        curve.append([int((choice==labels).sum()) for choice in (protected, unprotected)])
        return protected,unprotected

    start = model_id(room.student)
    evaluate()
    for (axis,w,label),row in zip(LESSONS,teaching,strict=True):
        def answer(_):
            saved = json.loads(room.path.read_bytes())['data']['events'][-1]
            assert saved['end'] is None and saved['reply'] is None
            assert saved['prediction'] == int((row@room.reader.w).argmax())
            return str(1+label)
        assert room.teach(axis,row,answer,quiet)
        plain.decide(row,True)
        plain.pay(label)
        plain.seal()
        event = room.events[-1]
        assert model_id(room.student) == start
        logged.append(dict(text=w, axis=axis, label=label, predicted=event['prediction'],
                           step=event['end']['step'], anchors=len(room.reader.anchors)))
        protected,unprotected = evaluate()
    for (key,row),a,b in zip(probes.items(),protected,unprotected,strict=True):
        row.update(protected=int(a),unprotected=int(b))
    comparisons = {}
    for mode in ('whole','selected','lexical','unprotected','protected'):
        ok = {k:r[mode] == r['correct'] for k,r in probes.items()}
        by_role = {role:sum(ok[k] for k in ok if k[-1] == role) for role in ROLES}
        pairs = sum(ok[a,j,k,'amend'] and ok[a,j,k,'opposite']
                    for a in range(2) for j in range(4) for k in range(3))
        triples = sum(all(ok[a,j,k,'long'] for k in range(3)) for a in range(2) for j in range(4))
        comparisons[mode] = dict(correct=sum(ok.values()), by_role=by_role,
                                 twins=pairs, long_triples=triples)
    passed = comparisons['protected']['correct'] > max(comparisons[k]['correct']
                                                       for k in ('whole','selected','lexical'))
    return dict(teach=logged, billed=room.reader.count, anchors=len(room.reader.anchors),
                payload=room.reader.payload, scores=comparisons, curve=curve, gate=passed,
                direct_features_equal=True, probes=[{k:v for k,v in r.items() if k!='x'}
                                                      for r in probes.values()])


def quiet(_):
    pass


def lesson(room: Room, spec: tuple, row: dict, engine, replay: list | None, review: bool,
           pause: bool = False) -> tuple:
    """Only the external scripted instructor knows the intended task and correct side."""
    a,j,k,role,hidden,side = spec
    explicit = row['correct']
    task = (explicit,hidden,side) if a == 0 else (hidden,explicit,side)
    prompt = room.scores(row['x'])
    replies = []
    displayed = []
    observed = []

    def connect(room):
        forecast = room.predictor.menu

        def menu(prefix, axis, guess, pts):
            values = forecast(prefix,axis,guess,pts)
            observed[:] = [prefix,pts,values]
            return values

        def answer(_):
            prefix,pts,values = observed
            stored = json.loads(room.path.read_bytes())['data']['events'][-1]
            last = stored['rows'][-1]
            d = last['decision']
            assert last['bit'] is None and last['step'] is None
            assert d['before'] == model_id(room.student)
            if pause and len(replies)==1:
                return 'q'
            pair = d['pair']
            if replay is None:
                bit = judge(engine,prefix,task,pair)
            else:
                bit = replay[len(replies)]['bit']
            # Only the assessor sees the private rule. This does not affect the learner.
            exact = values if stored['explicit']==explicit else forecast(prefix,1-a,explicit,pts)
            p,q = [pts.index(i) for i in pair]
            delta = side*(exact[q,hidden]-exact[p,hidden])
            oracle = int(delta>1.e-12 or (abs(delta)<=1.e-12 and pair[1]<pair[0]))
            replies.append(dict(digest=d['digest'], pair=pair, action=d['action'], bit=bit,
                                given_task=oracle, changed=d['alternative']!=pair if not review else None,
                                calls=1+int(task[0]!=0)))
            return str(1+bit)
        room.predictor.menu = menu
        return answer,forecast

    answer,forecast = connect(room)
    if review:
        assert room.review(1,answer,quiet)
    else:
        done = room.start(1-a,'清风',row['x'],answer,displayed.append)
        if pause:
            assert not done and len(room.student.cards)==1
            raw = room.path.read_bytes()
            check = Room(room.path)
            assert not check.resume(readonly=True) and check.path.read_bytes() == raw
            assert model_id(check.student) == model_id(room.student)
            room = Room(room.path)
            answer,forecast = connect(room)
            interrupted = displayed[-1]
            displayed.clear()
            pause = False
            assert room.resume(answer,displayed.append) and displayed[0] == interrupted
        else:
            assert done
    room.predictor.menu = forecast
    event = room.events[-1]
    assert event['explicit'] == int(np.argmax(prompt))
    assert all(game[-2:]==[100,100] for game in event['end']['games'])
    assert len(replies) == (8 if review else sum(r['step'] is not None for r in event['rows']))
    if not review:
        assert 2 <= len(replies) <= 4
    final = room.student.read(event['end']['index']-1)[:6].reshape(2,3)
    summary = dict(spec=spec, review=review, games=len(event['end']['games']), asked=len(replies),
                   predicted=event['explicit'], explicit=explicit, hidden=int(final.sum(0).argmax()),
                   sign=1 if final.sum(1).argmax()==0 else -1, rules=task, receipts=replies,
                   correct=sum(r['action']==r['bit'] for r in replies),
                   given_task_correct=sum(r['given_task']==r['bit'] for r in replies),
                   prior=event['rows'][0]['decision']['credit'], end=event['mixture']['credit'],
                   nonzero=sum(r['step'] is not None and r['step'][0]>1.e-12 for r in event['rows']),
                   drift=event['mixture']['drift'], digest=event['mixture']['model'])
    return room,summary


def coach(room: Room, engine, observed: dict, replay: dict|None) -> list:
    rows = []
    old = []
    for i,spec in enumerate(GAMES + (GAMES[0],)):
        review = i == len(GAMES)
        before = model_id(room.student)
        receipts = replay['lesson'][i]['receipts'] if replay else None
        room,summary = lesson(room,spec,observed[spec[:4]],engine,receipts,review,pause=i==0)
        for k,saved in enumerate(old):
            np.testing.assert_allclose(saved,room.student.recall(k),atol=1.e-12,rtol=0.)
        if review:
            assert model_id(room.student) == before and summary['nonzero']==0
        else:
            old.append(room.student.recall(i))
        rows.append(summary)
    assert len(room.lessons)==7 and len(room.student.blocks)==2
    before = model_id(room.student)
    assert room.start(0,'整课跳过',observed[GAMES[0][:4]]['x'],lambda _:'s',quiet)
    assert room.events[-1]['end']['index']==0 and model_id(room.student)==before
    assert all(h[-2:]==[100,100] for h in room.events[-1]['end']['games'])
    raw = room.path.read_text()
    assert all(r['word'] not in raw for r in observed.values())
    assert all(w not in raw for _,w,_ in LESSONS)
    assert room.path.stat().st_mode & 0o777 == 0o600
    restored = Room(room.path)
    assert restored.resume(readonly=True) and restored.report()==room.report()
    assert model_id(restored.student)==before and restored.games==17
    assert reader_id(restored.reader)==reader_id(room.reader)
    assert room.path.read_text()==raw
    return rows


def main() -> None:
    """An existing record is checked by replay, without new engine replies."""
    reference = json.loads(OUT.read_bytes()) if OUT.exists() else None
    torch.cuda.reset_peak_memory_stats()
    teaching,observed,count = language()
    print('Qwen peak allocated bytes',torch.cuda.max_memory_allocated(),flush=True)
    torch.cuda.empty_cache()
    print('Qwen distinct clauses', count, flush=True)
    with TemporaryDirectory(prefix='soundings45-live-') as directory:
        room = Room(Path(directory)/'scripted.json',new=True)
        assert room.resume()
        initial = language_stream(room,teaching,observed)
        print('language',initial['scores'], flush=True)
        if reference:
            rows = coach(room,None,observed,reference)
        else:
            with env.SayuriGTPClient(*env.discover_sayuri_paths(),board_size=10,
                                     threads=1,playouts=1) as engine:
                rows = coach(room,engine,observed,None)
        result = dict(source='authored clauses and paid Sayuri choices, no human',
                      policy=POLICY, weights=room.data['weights'], contract=room.data['contract'],
                      teacher=env.lock(('experiments/crossing42_run.py','experiments/inlet40_change.py')),
                      script=sha256(Path(__file__).read_bytes()).hexdigest(),
                      semantics=initial, clauses=count, lesson=rows, games=17, sealed=7, reviews=1,
                      bills=dict(semantics=12, training=sum(r['asked'] for r in rows[:-1]),
                                 review=8, calls=sum(c['calls'] for r in rows for c in r['receipts'])),
                      resumed=True, skipped_rolled_back=True, read_only=True)
    print(result['bills'], flush=True)
    if reference:
        assert json.loads(packed(result)) == reference
    else:
        with OUT.open('x') as f:
            json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)


if __name__ == '__main__':
    main()
