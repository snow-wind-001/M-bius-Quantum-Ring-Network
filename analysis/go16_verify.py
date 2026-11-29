"""Replay every reported game, check feedback isolation, then aggregate paired comparisons."""
from __future__ import annotations

import argparse
import math
import statistics as st
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import go16_coaching as run
from experiments import go16_local_review as extra
from experiments import go16_tenuki as transfer
from analysis.go15_verify import referee
from mqr.go import GoBoard


def mean(xs):
    return st.mean(xs)


def paired(values: list[float]) -> dict:
    if len(values) != 5:
        raise ValueError('This descriptive paired t interval uses four degrees of freedom')
    center = mean(values)
    half = 2.776445105 * st.stdev(values) / math.sqrt(len(values))
    return {'mean':center,'interval':[center-half,center+half], 'by_seed':values}


def check_game(g: dict) -> None:
    board = GoBoard(10,komi=5.5)
    assert g['moves'][:len(g['opening'])] == g['opening']
    turns = passes = 0
    for ply,move in enumerate(g['moves']):
        if ply >= len(g['opening']) and board.to_play == g['color']:
            turns += 1
            passes += move == board.pass_action
        board.play(move)
    assert board.game_over and board.consecutive_passes == 2 and turns == g['student_turns']
    assert passes == g['student_passes'] and g['moves'][-2:] == [100,100]
    assert g['margin'] == g['color'] * board.score()['margin_black']
    assert g['win'] == int(board.winner()==g['color'])
    for d in g['decisions']:
        assert g['moves'][d['ply']] == d['student'] and d['ply'] >= len(g['opening'])
        assert (d['ply'] % 2 == 0) == (g['color'] == 1)


def check_reviews(games: list[dict], rows: list[dict], *, child_budget: int) -> set:
    mapping = {g['index']:g for g in games}
    keys = set()
    assert all(Counter(r['game'] for r in rows)[index]==4 for index in mapping)
    assert len(rows) == 4*len(games) == len({(r['game'],r['ply']) for r in rows})
    for g in games:
        check_game(g)
    for r in rows:
        g = mapping[r['game']]
        assert r['history'] == g['moves'][:r['ply']] and r['student'] == g['moves'][r['ply']]
        board = run.teaching.replay(r['history'])
        assert board.to_play == g['color'] and r['legal'] == board.legal_moves()
        keys.add(board.position_key())
        assert r['teacher'] == r['root']['action'] and r['teacher'] in r['legal']
        assert r['root']['budget'] == 16 and r['root']['terminal'] is False
        for action,branch in r['branches'].items():
            child = board.copy(); child.play(int(action))
            assert branch['budget'] == (0 if child.game_over else child_budget)
            if child.game_over:
                assert branch['score_lead'] == child.to_play * child.score()['margin_black']
            else:
                assert child.is_legal(branch['action'])
        for name,action in [('gain',r['student']),('local_gain',r.get('k1'))]:
            if name not in r:
                continue
            lead = r['branches'][str(r['teacher'])]['score_lead']
            rival = r['branches'][str(action)]['score_lead'] if action is not None else None
            expected = 0. if action==r['teacher'] else None if lead is None or rival is None else rival-lead
            assert r[name] == expected
        calls = [r['root'], *r['branches'].values()]
        assert r['calls'] == sum(not s['terminal'] for s in calls)
        assert r['visits'] == sum(s['root_visits'] or 0 for s in calls)
        assert r['unreported_visits'] == sum(s['root_visits'] is None for s in calls)
        assert r['simulations'] == sum(s['budget'] for s in calls) <= 32
    return keys


def game_stats(entries: list[dict]) -> dict:
    gs = [g for e in entries for g in e['games']]
    assert len(gs)==120
    return {'wins':sum(g['win'] for g in gs),'games':len(gs),'margin':mean(g['margin'] for g in gs),
            'turns':sum(g['student_turns'] for g in gs),'passes':sum(g['student_passes'] for g in gs),
            'plies':[min(len(g['moves']) for g in gs),max(len(g['moves']) for g in gs)],
            'by_opponent':{str(i):sum(g['win'] for g in gs if g['opponent']==i) for i in (0,1)}}


def pair_games(es: list[dict], refs: list[dict]) -> dict:
    ds,ws = [],[]
    changed = flips = 0
    for e,ref in zip(es,refs,strict=True):
        a,b = e['games'],ref['games']
        assert [(g['index'],g['opening'],g['color'],g['opponent']) for g in a] == [(g['index'],g['opening'],g['color'],g['opponent']) for g in b]
        ds.append(mean(x['margin']-y['margin'] for x,y in zip(a,b)))
        ws.append(100*mean(x['win']-y['win'] for x,y in zip(a,b)))
        changed += sum(x['moves']!=y['moves'] for x,y in zip(a,b)); flips += sum(x['win']!=y['win'] for x,y in zip(a,b))
    return {'margin':paired(ds),'win_pp':paired(ws),'changed_games':changed,'changed_winner':flips}


def query_stats(rows: list[dict]) -> dict:
    return {'rows':len(rows),'agreement':sum(r['student']==r['teacher'] for r in rows),
        'qualified':sum((r['gain'] or 0)>1. for r in rows),'missing_gain':sum(r['gain'] is None for r in rows),
        'disagree':sum(r['disagree'] for r in rows),'local':sum(bool(r['local']) for r in rows),
        'outside_points':sum(bool(r['local']) and r['teacher']!=100 and r['teacher'] not in r['local'] for r in rows),
        'pass':sum(r['teacher']==100 for r in rows),
        **{key:sum(r[key] for r in rows) for key in ('calls','simulations','visits','unreported_visits','seconds')}}


def probe_stats(rows: list[dict]) -> dict:
    qualified = [r for r in rows if (r['gain'] or 0)>1.]
    outside = [r for r in qualified if r['outside'] and r['teacher']!=100]
    return {'rows':len(rows),'top1':sum(r['pick']==r['teacher'] for r in rows),'mean_rank':mean(r['teacher_rank'] for r in rows),
            'qualified':len(qualified),'pref':sum(r['gap']>0 for r in qualified), 'outside':len(outside),
            'outside_pref':sum(r['gap']>0 for r in outside),'outside_top1':sum(r['pick']==r['teacher'] for r in outside)}


def local_stats(rows: list[dict]) -> dict:
    result = {}
    for label in ('away','capture'):
        chosen = [r for r in rows if r['label']==label]
        result[label] = [sum(r['pred']==label for r in chosen),len(chosen)]
    return result


def verify_local_probe(row: dict, *, capture_positive: bool) -> None:
    board = run.teaching.replay(row['history'])
    values = []
    for move in row['local']:
        child = board.copy()
        child.play(move)
        values.append(referee(child,row['target'],board.board[row['target']],8))
    assert values == row['outcomes'] and set(values) == {-1,1}
    capture = row['local'][values.index(1)]
    if capture_positive:
        assert capture==row['capture']
        first,second = row['student'],capture
        positive,negative = 'capture','away'
    else:
        assert capture==row['student']
        first,second = capture,row['foreign']
        positive,negative = 'away','capture'
    if second is None:
        assert row['label'] is None
        return
    diffs = []
    for budget in (16,64):
        left,right = [row['branches'][f'{budget}_{a}']['score_lead'] for a in (first,second)]
        if None not in (left,right):
            diffs.append(left-right)
    expected = None
    if len(diffs)==2:
        if min(diffs)>1:
            expected = positive
        elif max(diffs)<-1:
            expected = negative
    assert row['label']==expected


def step_stats(entries: list[dict]) -> dict:
    steps = [s for e in entries for s in e['steps']]
    return {'attempts':len(steps),'accepted':sum(s['accepted'] for s in steps),
            'active':sum(s['active']>0 for s in steps),'raw_violations':sum(s['raw_violations'] for s in steps),
            'mean_step':mean(s['step_norm'] for s in steps) if steps else 0.,
            'backtracks':sum(s['backtracks'] for s in steps),'replay_reads':sum(s['replay_reads'] for s in steps),
            'seconds':sum(s['seconds'] for s in steps)}


def verify_models(seed: int) -> dict:
    """Recreate ALL evaluation games from checkpoints without constructing a teacher engine."""
    torch.set_num_threads(1)
    receipt = {}
    for prefix, source in [('', 'go16_coaching'), ('local-', 'go16_local_review')]:
        raw = run.load(run.OUT/f'{source}_{seed}.json')
        for arm,entry in raw['arms'].items():
            layout = 'identity' if arm.startswith('identity') else 'spatial'
            agent,encoder = run.study.build(seed, layout)
            path = run.CACHE/f'{prefix}{arm}-{seed}.pt'
            snapshot = torch.load(path, weights_only=True)
            assert (snapshot['seed'],snapshot['arm'],snapshot['source']) == (seed,arm,raw['source'])
            agent.load_state_dict(snapshot['agent'])
            expected = entry['games']
            schedule = [{k:g[k] for k in ('index','key','color','opponent','opening')} for g in expected]
            played = run.games(agent.eval(),encoder,None,schedule,collect=False)
            assert all((a['moves'],a['margin'],a['win'])==(b['moves'],b['margin'],b['win'])
                       for a,b in zip(played,expected,strict=True))
            receipt[prefix+arm] = {'games':len(played),'plies':sum(len(g['moves']) for g in played),
                                   'sha256':run.fingerprint(path)}
    return receipt


@torch.no_grad()
def history_readout(seed: int) -> dict:
    """Keep the current board, last-move plane and referee mask; reset only the preceding ring state."""
    torch.set_num_threads(1)
    raw = run.load(run.OUT/f'go16_coaching_{seed}.json')
    old_a = run.study.old.materialize(run.load(run.OUT/f'go15_holdout_{seed}.json')['rows']['a'])
    rows = raw['probe_rows']
    out = {}
    for arm,e in raw['arms'].items():
        agent,enc = run.study.build(seed,'identity' if arm.startswith('identity') else 'spatial')
        model = torch.load(run.CACHE/f'{arm}-{seed}.pt',weights_only=True)
        assert model['source']==raw['source']
        agent.load_state_dict(model['agent']); agent.eval()
        visible = torch.cat([enc.encode_board(run.teaching.replay(r['history'])) for r in rows])
        scores = run.history_output(agent,visible.unsqueeze(0)).policy_logits
        reset = []
        for r,x in zip(rows,scores,strict=True):
            legal = r['legal']
            reset.append({'pick':legal[int(x[legal].argmax())],'gap':float(x[r['teacher']]-x[r['student']])})
        full = e['diagnostics']['probe']
        kept = run.study.old.evaluate(agent,old_a,intervention='reset')
        out[arm] = {'reset_a':kept['accuracy'],'reset_a_pairs':kept['both_correct'],
                    'changed':sum(x['pick']!=y['pick'] for x,y in zip(full,reset)),
                    'full_teacher':sum(x['pick']==r['teacher'] for x,r in zip(full,rows)),
                    'reset_teacher':sum(x['pick']==r['teacher'] for x,r in zip(reset,rows)),
                    'full_preference':sum(x['gap']>0 and (r['gain'] or 0)>1 for x,r in zip(full,rows)),
                    'reset_preference':sum(x['gap']>0 and (r['gain'] or 0)>1 for x,r in zip(reset,rows)),
                    'reset_probe':reset}
    return out


def main() -> None:
    seeds = run.study.go.SEEDS
    raw = [run.load(run.OUT/f'go16_coaching_{s}.json') for s in seeds]
    second = [run.load(run.OUT/f'go16_local_review_{s}.json') for s in seeds]
    labels = run.load(run.OUT/'go16_tenuki_labels.json'); decisions = run.load(run.OUT/'go16_tenuki_results.json')
    summary = {'seeds':seeds,'primary':{},'pairwise':{},'stream':{},'additional':{},'transfer':{}}
    train_keys, probe_keys, new_keys = set(),set(),set()
    main_openings, new_openings = set(),set()
    for j,k in zip(raw,second,strict=True):
        assert j['seed']==k['seed'] and j['source']=={p.name:run.fingerprint(p) for p in (Path(run.__file__),Path(run.teaching.__file__),ROOT/'analysis/go16_plan.md')}
        assert k['source']=={p.name:run.fingerprint(p) for p in (Path(extra.__file__),Path(run.__file__),Path(run.teaching.__file__))}
        probe_keys |= check_reviews(j['probe_games'],j['probe_rows'],child_budget=8)
        assert len(j['probe_rows'])==16
        for stream in j['streams'].values():
            assert len(stream)==4
            for window in stream:
                train_keys |= check_reviews(window['games'],window['reviews'],child_budget=8)
        for name,e in j['arms'].items():
            assert len(e['games'])==24
            for g in e['games']:
                check_game(g);main_openings.add(g['key'])
            assert len(e['steps'])==(0 if name.endswith('frozen') else 4)
            assert all(s['feedback']==16 and s['replay_reads']==4 for s in e['steps'])
            if name in j['streams']:
                assert all(r['pick']==r['student'] for w in e['curve'] for r in w['train_before'])
            actual=sum(m<f-1e-5 for m,f in zip(e['diagnostics']['anchor_margins'],e['floors'],strict=True))
            assert actual==e['diagnostics']['floor_violations'] and (not actual or name=='orth_replay')
        for w in k['streams']:
            new_keys |= check_reviews(w['games'],w['reviews'],child_budget=5)
        for e in k['arms'].values():
            assert e['floor_violations']==0
            for g in e['games']:
                check_game(g);new_openings.add(g['key'])
    for j,k in zip(raw,second):
        training = {g['key'] for w in j['streams']['orth_active'] for g in w['games']}
        assert training.isdisjoint(main_openings) and training.isdisjoint(g['key'] for g in j['probe_games'])
        assert new_openings.isdisjoint(g['key'] for w in k['streams'] for g in w['games'])
    transfer_keys = {run.teaching.replay(r['history']).position_key() for r in labels['rows']}
    secondary_probe_keys = {run.teaching.replay(r['history']).position_key() for j in second for r in j['probe']}
    assert labels['signature']['source']==run.fingerprint(Path(transfer.__file__))
    for row in labels['rows']:
        verify_local_probe(row,capture_positive=False)
    for j in second:
        for row in j['probe']:
            verify_local_probe(row,capture_positive=True)
    assert main_openings.isdisjoint(new_openings)
    assert train_keys.isdisjoint(probe_keys|transfer_keys|secondary_probe_keys) and new_keys.isdisjoint(secondary_probe_keys)
    for arm in run.ARMS:
        es = [j['arms'][arm] for j in raw]; ds=[e['diagnostics'] for e in es]
        frozen = 'identity_frozen' if arm.startswith('identity') else 'orth_frozen'
        reference = [j['arms'][frozen] for j in raw]
        summary['primary'][arm] = dict(game_stats(es),steps=step_stats(es),
            old_a=mean(d['a']['accuracy'] for d in ds), a_paired=sum(d['a']['both_correct'] for d in ds),
            rule_b=mean(d['b']['accuracy'] for d in ds),floors=sum(d['floor_violations'] for d in ds),
            probe=probe_stats([r for d in ds for r in d['probe']]), example=[d['example'] for d in ds],
            tactical={key:{field:sum(d['local'][key][field] for d in ds) for field in ('correct','total')} for key in ('ordinary','remote')},
            guard_bytes=es[0]['guard_bytes'],parameters=es[0]['parameters'],replay_bytes=es[0]['replay_bytes'])
        summary['pairwise'][arm]=pair_games(es,reference)
        if es[0]['curve']:
            summary['primary'][arm]['curve']=[probe_stats([r for e in es for r in e['curve'][i]['probe']]) for i in range(4)]
            summary['primary'][arm]['train']={stage:probe_stats([r for e in es for w in e['curve'] for r in w[stage]]) for stage in ('train_before','train_after')}
        summary['transfer'][arm]=local_stats(decisions['predictions'][arm])
    for first,last in [('orth_active','orth_random'),('orth_active','orth_replay'),('orth_active','identity_shared')]:
        summary['pairwise'][first+' minus '+last]=pair_games([j['arms'][first] for j in raw],[j['arms'][last] for j in raw])
    orth_gain = summary['pairwise']['orth_active']['margin']['by_seed']
    identity_gain = summary['pairwise']['identity_shared']['margin']['by_seed']
    summary['geometry_gain_difference'] = paired([a-b for a,b in zip(orth_gain,identity_gain,strict=True)])
    for mode in ('orth_active','orth_random'):
        summary['stream'][mode]=query_stats([r for j in raw for w in j['streams'][mode] for r in w['reviews']])
    summary['stream']['probe']=query_stats([r for j in raw for r in j['probe_rows']])
    summary['stream']['three_way']=query_stats([r for j in second for w in j['streams'] for r in w['reviews']])
    for key in ('frozen','played','with_local'):
        es=[j['arms'][key] for j in second]
        summary['additional'][key]=dict(game_stats(es),steps=step_stats(es),old_a=mean(e['old_a']['accuracy'] for e in es),
            floors=sum(e['floor_violations'] for e in es),local=local_stats([r for e in es for r in e['probe']]),
            changed_comparisons=sum(s['changed_comparisons'] for e in es for s in e['steps']),
            relative_to_frozen=pair_games(es,[j['arms']['frozen'] for j in second]))
    summary['additional']['with_local_minus_played']=pair_games([j['arms']['with_local'] for j in second],[j['arms']['played'] for j in second])
    game_counts = {'teaching_games':sum(len(w['games']) for j in raw for stream in j['streams'].values() for w in stream)
                                   +sum(len(w['games']) for j in second for w in j['streams']),
                   'primary_probe_games':sum(len(j['probe_games']) for j in raw),
                   'primary_matches':sum(len(e['games']) for j in raw for e in j['arms'].values()),
                   'additional_matches':sum(len(e['games']) for j in second for e in j['arms'].values())}
    summary['audit']={**game_counts, 'all_complete_games':sum(game_counts.values()),
        'primary_training_unique_boards':len(train_keys),'primary_probe_unique_boards':len(probe_keys),
        'tenuki_boards':len(transfer_keys),'fresh_local_boards':len(secondary_probe_keys),
        'tenuki_abstain':sum(r['label'] is None for r in labels['rows']),
        'fresh_local_abstain':sum(r['label'] is None for j in second for r in j['probe']),
        'weights_sha256':raw[0]['teacher']['weights'],'teacher_version':raw[0]['teacher']['version']}
    assert summary['audit']['all_complete_games']==1340
    run.save(run.OUT/'go16_summary.json',summary)
    print('Verified',summary['audit'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',action='store_true',help='Also reproduce all evaluation moves from saved student weights')
    parser.add_argument('--history',action='store_true',help='Compare full and reset history on identical held-out positions')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    main()
    if args.models:
        seeds=run.study.go.SEEDS
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            audit=dict(zip(seeds,pool.map(verify_models,seeds),strict=True))
        total=sum(r['games'] for seed in audit.values() for r in seed.values())
        assert total == 1080
        run.save(run.OUT/'go16_model_audit.json',{'verified_games':total,'seeds':audit})
        print('Reproduced',total,'teacher-free game trajectories from 45 student checkpoints')
    if args.history:
        seeds=run.study.go.SEEDS
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            audit=dict(zip(seeds,pool.map(history_readout,seeds),strict=True))
        run.save(run.OUT/'go16_history_ablation.json',{'seeds':audit})
