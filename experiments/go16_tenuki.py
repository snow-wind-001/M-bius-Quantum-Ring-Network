"""Independent reachable-board check of taking a local capture versus playing elsewhere.

Choose up to eight distinct previous Go15 positions per seed, before querying the teacher.
Exclude all twenty feasibility-pilot boards. One local option must capture and the other
must escape in the nine-ply pursuit game. Compare the capturing move with an off-pair,
non-pass move selected by unrestricted 32-playout search (highest-visit off-pair child
if the recommendation is local or pass). Blind labels require >1 point in the same
direction at BOTH 16 and 64 playouts per child. Retain abstentions and both directions.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import go16_coaching as run
from mqr.go import GoBoard
from mqr.sayuri import SayuriGTPClient, discover_sayuri_paths
from mqr.studies import go_coaching as study
from mqr.studies.go_tactics import pursuit


def board_key(board: GoBoard) -> tuple:
    return tuple(board.board), board.to_play


def select(seed: int, seen: set) -> list[dict]:
    candidates = []
    for g in run.load(run.OUT/f'go15_games_{seed}.json')['games']:
        board = GoBoard(10, komi=5.5)
        queries = {row[0]:row for row in g['queries']}
        for ply,action in enumerate(g['moves']):
            if ply in queries and board_key(board) not in seen:
                _,target,a,b,*_ = queries[ply]
                outcomes = []
                for move in (a,b):
                    child = board.copy(); child.play(move)
                    outcomes.append(pursuit(child,target,board.board[target],8)[0])
                if set(outcomes)=={-1,1}:
                    candidates.append((board_key(board),dict(seed=seed,game=g['index'],depth=g['depth'],target=target,
                        history=board.move_history.copy(),student=(a,b)[outcomes.index(1)],local=[a,b],outcomes=outcomes)))
            board.play(action)
    random.Random(seed+1609400).shuffle(candidates)
    selected, counts = [], {}
    for key, row in candidates:
        if key in seen or counts.get(row['game'],0)>=2:
            continue
        selected.append(row); seen.add(key)
        counts[row['game']] = counts.get(row['game'],0)+1
        if len(selected)==8:
            break
    return selected


def label(engine, row: dict) -> dict:
    board = study.replay(row['history'])
    root = study.engine_search(engine,board,32)
    outside = [a for a in board.legal_moves(include_pass=False) if a not in row['local']]
    rivals = [root['action']] + [c['move'] for c in sorted(root['children'],key=lambda c:-c['visits'])]
    other = next((move for move in rivals if move in outside),None)
    result = dict(row,root=root,legal=board.legal_moves(),foreign=other,branches={},diffs={},label=None)
    if other is None:
        return result
    for budget in (16,64):
        leads = []
        for action in (row['student'],other):
            child = board.copy(); child.play(action)
            res = study.engine_search(engine,child,budget)
            result['branches'][f'{budget}_{action}'] = res
            leads.append(res['score_lead'])
        if None not in leads:
            result['diffs'][str(budget)] = leads[0] - leads[1]
    ds = list(result['diffs'].values())
    if len(ds)==2:
        if min(ds)>1.:
            result['label'] = 'away'
        elif max(ds)<-1.:
            result['label'] = 'capture'
    return result


def main(binary: Path, weights: Path, labels_only: bool) -> None:
    torch.set_num_threads(1)
    path = run.OUT / 'go16_tenuki_labels.json'
    signature = {'source':run.fingerprint(Path(__file__)), 'teacher_source':run.fingerprint(Path(study.__file__)),
                 'teacher_binary':run.fingerprint(binary),'weights':run.fingerprint(weights)}
    if not path.exists() or run.load(path)['signature']!=signature:
        pilot = run.load(run.OUT/'go15_coaching_feasibility_probe.json')['sample']
        seen = {board_key(study.replay(r['history'])) for r in pilot}
        selected = [r for seed in run.study.go.SEEDS for r in select(seed,seen)]
        with tempfile.TemporaryDirectory() as scratch:
            os.chdir(scratch)
            with SayuriGTPClient(binary,weights,board_size=10,komi=5.5,threads=1,playouts=64,
                                 friendly_pass=False,scoring_rule='area',timeout=90) as engine:
                engine.command('sayuri-setoption name resign threshold value 0')
                engine.command('sayuri-setoption name reuse tree value false')
                rows = [label(engine,row) for row in selected]
            os.chdir(ROOT)
        run.save(path,{'signature':signature,'rows':rows})
    rows = run.load(path)['rows']
    if labels_only:
        print('scored',len(rows),'stable',sum(r['label'] is not None for r in rows),flush=True)
        return
    predictions = {}
    for seed in run.study.go.SEEDS:
        subset = [r for r in rows if r['seed']==seed and r['label'] is not None]
        raw = run.load(run.OUT/f'go16_coaching_{seed}.json')
        for arm in run.ARMS:
            layout = 'identity' if arm.startswith('identity') else 'spatial'
            agent, encoder = run.study.build(seed,layout)
            snapshot = torch.load(run.CACHE/f'{arm}-{seed}.pt', weights_only=True)
            assert snapshot['source']==raw['source']
            agent.load_state_dict(snapshot['agent'])
            if not subset:
                continue
            with torch.no_grad():
                scores = study.prefix_policy(agent.eval(),encoder,[r['history'] for r in subset])
            for x,r in zip(scores,subset):
                gap=float(x[r['foreign']]-x[r['student']]); pred='away' if gap>0 else 'capture' if gap<0 else 'tie'
                predictions.setdefault(arm,[]).append(dict(seed=seed,game=r['game'],ply=len(r['history']),label=r['label'],
                    gap=gap,pred=pred,correct=(pred==r['label']),choice=r['legal'][int(x[r['legal']].argmax())],
                    reference=r['foreign'] if r['label']=='away' else r['student']))
    run.save(run.OUT/'go16_tenuki_results.json',{'source':signature,'predictions':predictions})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sayuri-binary',type=Path); parser.add_argument('--sayuri-weights',type=Path)
    parser.add_argument('--labels-only',action='store_true'); args=parser.parse_args()
    if args.sayuri_binary is None or args.sayuri_weights is None:
        default_binary,default_weights=discover_sayuri_paths()
    main((args.sayuri_binary or default_binary).resolve(),(args.sayuri_weights or default_weights).resolve(),args.labels_only)
