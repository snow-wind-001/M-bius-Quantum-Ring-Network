"""Exploratory three-way coaching after Go16, with new training, games and local probes.

On 16 fresh games/seed, reserve up to two of four questions per game for a disagreement
between the actual whole-board action and the K1 local recommendation (outside the pair).
Ask for the same 16 root and up to three five-playout child searches in both ablations.
Both models use the same recorded feedback and root visits. When the local move differs
from the teacher and independently scores over one point worse, the treatment uses that
local move as the negative for its preference loss. The actual-move control uses the
played move. One policy update per 16 reviews. Use new, paired teacher-free test games.

Sample up to twelve distinct positions/seed on NEW frozen test games where the frozen
whole-board student played outside the local pair. The pursuit referee must certify a
unique local capture. Evaluate actual versus capturing moves at 16 and 64 playouts per
child. Only gaps >1 point in the same direction count. Report both labels and abstentions.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import go16_coaching as run
from mqr.sayuri import SayuriGTPClient,discover_sayuri_paths
from mqr.go import GoBoard
from mqr.studies import go_coaching as basic
from mqr.studies.go_tactics import pursuit


def sample_questions(game: dict, seed: int) -> list[dict]:
    rng = random.Random(seed*1000000 + 2*game['key'] + (game['color']==-1))
    rows = game['decisions']
    eligible = [i for i,r in enumerate(rows) if r['local'] and r['student'] not in r['local']]
    picked = rng.sample(eligible,min(2,len(eligible)))
    picked += rng.sample([i for i in range(len(rows)) if i not in picked],4-len(picked))
    return [rows[i] for i in sorted(picked)]


def three_way(engine, game: dict, row: dict) -> dict:
    start=time.perf_counter()
    ply=row['ply']; student=row['student']
    assert game['moves'][ply]==student
    history=game['moves'][:ply]; board=basic.replay(history)
    root=basic.engine_search(engine,board,16); teacher=root['action']
    local=row.get('k1'); branches={}
    for action in dict.fromkeys(a for a in (student,teacher,local) if a is not None):
        b=board.copy();b.play(action);branches[str(action)]=basic.engine_search(engine,b,5)
    def gain(action):
        if action==teacher:
            return 0.
        if action is None:
            return None
        left,right=branches[str(action)]['score_lead'],branches[str(teacher)]['score_lead']
        return None if left is None or right is None else left-right
    searches=[root,*branches.values()]
    return dict(row,history=history,game=game['index'],legal=board.legal_moves(),root=root,branches=branches,
                teacher=teacher,gain=gain(student),local_gain=gain(local),calls=sum(not s['terminal'] for s in searches),
                simulations=sum(s['budget'] for s in searches),visits=sum(s['root_visits'] or 0 for s in searches),
                unreported_visits=sum(s['root_visits'] is None for s in searches),seconds=time.perf_counter()-start)


def preference_rows(rows: list[dict], with_local: bool) -> tuple[list[dict],int]:
    """Adapt only the loss comparator; keep recorded played actions and teacher visit distributions intact."""
    out=[]; changes=0
    for row in rows:
        if with_local and row.get('local_gain') is not None and row['local_gain']>1 and row['k1']!=row['student']:
            out.append(dict(row, student=row['k1'], gain=row['local_gain']))
            changes+=1
        else:
            out.append(row)
    return out,changes


def local_probe(engine, games: list[dict], seed: int) -> list[dict]:
    pool=[];seen=set()
    for game in games:
        board=GoBoard(10,komi=5.5)
        decisions={r['ply']:r for r in game['decisions']}
        for ply,action in enumerate(game['moves']):
            d=decisions.get(ply)
            if d and d['local'] and action not in d['local'] and action!=100:
                key=(tuple(board.board),board.to_play)
                if key not in seen:
                    results=[]
                    for candidate in d['local']:
                        child=board.copy();child.play(candidate)
                        results.append(pursuit(child,d['target'],board.board[d['target']],8)[0])
                    if set(results)=={-1,1}:
                        seen.add(key)
                        pool.append(dict(d,game=game['index'],history=game['moves'][:ply],legal=board.legal_moves(),
                                         capture=d['local'][results.index(1)],outcomes=results))
            board.play(action)
    random.Random(seed+890401).shuffle(pool)
    picked=[];game_count={}
    for row in pool:
        idx=row['game']
        if game_count.get(idx,0)>=2:
            continue
        game_count[idx]=game_count.get(idx,0)+1
        board=basic.replay(row['history']);branches={};diffs=[]
        for budget in (16,64):
            scores=[]
            for move in (row['student'],row['capture']):
                child=board.copy();child.play(move);res=basic.engine_search(engine,child,budget)
                branches[f'{budget}_{move}']=res;scores.append(res['score_lead'])
            diffs.append(None if None in scores else scores[0]-scores[1])
        label=None
        if None not in diffs:
            if min(diffs)>1:
                label='capture'
            elif max(diffs)<-1:
                label='away'
        picked.append(dict(row,branches=branches,diffs=diffs,label=label))
        if len(picked)==12:
            break
    return picked


@torch.no_grad()
def local_choices(agent,encoder,rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    scores=basic.prefix_policy(agent,encoder,[r['history'] for r in rows]);out=[]
    for logits,r in zip(scores,rows):
        gap=float(logits[r['capture']]-logits[r['student']]);pred='capture' if gap>0 else 'away' if gap<0 else 'tie'
        out.append(dict(pred=pred,label=r['label'],gap=gap,choice=r['legal'][int(logits[r['legal']].argmax())]))
    return out


def execute(seed: int, binary: Path, weights: Path) -> None:
    torch.set_num_threads(1)
    states,head,anchor,buffer,data,hashes=run.prepare(seed)
    agents={key:run.initialize(seed,'orth',states)[0] for key in ('frozen','played','with_local')}
    _,enc=run.initialize(seed,'orth',states)
    with torch.no_grad():
        floors=.5*(2*anchor.labels-1)*run.queried_logits(run.history_output(agents['frozen'],anchor.features),anchor.queries)
    learners={k:basic.CoachingLearner(a,enc,run.ReadableBehaviorConstraint(anchor,floors)) for k,a in agents.items() if k!='frozen'}
    train=run.match_specs(seed+100000,'training',16);test=run.match_specs(seed+100000,'match',24)
    result={'seed':seed,'source':{p.name:run.fingerprint(p) for p in (Path(__file__),Path(run.__file__),Path(basic.__file__))},
            'teacher':{'binary':run.fingerprint(binary),'weights':run.fingerprint(weights)},'checkpoints':hashes,
            'streams':[],'arms':{k:{'steps':[]} for k in agents}}
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)
        with SayuriGTPClient(binary,weights,board_size=10,komi=5.5,threads=1,playouts=64,friendly_pass=False,scoring_rule='area',timeout=90) as engine:
            engine.command('sayuri-setoption name resign threshold value 0');engine.command('sayuri-setoption name reuse tree value false')
            frozen_games=run.games(agents['frozen'],enc,head,test,collect=True)
            result['probe']=local_probe(engine,frozen_games,seed)
            for window in range(4):
                games=run.games(agents['with_local'],enc,head,train[4*window:4*window+4],collect=True)
                rows=[three_way(engine,g,r) for g in games for r in sample_questions(g,seed)]
                result['streams'].append({'games':games,'reviews':rows})
                for key,learner in learners.items():
                    targets,count=preference_rows(rows,key=='with_local')
                    step=learner.step(targets,buffer.get([2*window,2*window+1]))
                    result['arms'][key]['steps'].append(dict(step,changed_comparisons=count))
        os.chdir(ROOT)
    for key,a in agents.items():
        entry=result['arms'][key];entry['games']=frozen_games if key=='frozen' else run.games(a,enc,head,test,collect=False)
        entry['probe']=local_choices(a,enc,result['probe']);entry['old_a']=run.study.metrics(run.study.old.evaluate(a,data['a']))
        with torch.no_grad():
            margins=(2*anchor.labels-1)*run.queried_logits(run.history_output(a,anchor.features),anchor.queries)
            entry['floor_violations']=int((margins<floors-1e-5).sum())
        run.study.go.prior.save_torch({'agent':a.state_dict(),'source':result['source'],'seed':seed,'arm':key},run.CACHE/f'local-{key}-{seed}.pt')
    run.save(run.OUT/f'go16_local_review_{seed}.json',result)
    print(seed,'three-way coaching completed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sayuri-binary',type=Path);p.add_argument('--sayuri-weights',type=Path)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--seeds',nargs='+',type=int,default=list(run.study.go.SEEDS))
    args=p.parse_args();binary,weights=discover_sayuri_paths() if (args.sayuri_binary is None or args.sayuri_weights is None) else (None,None)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute,args.seeds,[(args.sayuri_binary or binary).resolve()]*len(args.seeds),[(args.sayuri_weights or weights).resolve()]*len(args.seeds)))
