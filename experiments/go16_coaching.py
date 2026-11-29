"""Sparse teacher reviews of a student's own complete games on a 10×10 board."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import go15_online as study
from experiments import go15_tactical as tactical
from mqr.go import DefensiveGoTeacher, GoBoard, HeuristicGoTeacher
from mqr.go_feasible import ReadableBehaviorConstraint
from mqr.go_research import OnlineRuleLearner, history_output, queried_logits, task_parameters
from mqr.sayuri import SayuriGTPClient, discover_sayuri_paths
from mqr.studies import go_coaching as teaching
from mqr.studies.go_replay import PackedPairReplay
from mqr.studies.go_tactics import TacticalProblem, TacticalReader, TacticalWorkHead
from mqr.temporal import TemporalMQRState

OUT = ROOT / 'analysis/results'
CACHE = ROOT / 'checkpoints/go16'
ARMS = ('orth_frozen', 'orth_random', 'orth_active', 'orth_replay', 'identity_frozen', 'identity_shared')


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n')
    tmp.replace(path)


def fingerprint(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def match_specs(seed: int, split: str, count: int) -> list[dict]:
    """Nonoverlapping opening streams, paired by color; constant across conditions."""
    offset = {'training': 0, 'probe': 1000, 'match': 2000}[split]
    lengths = (4, 24, 60) if split == 'match' else (4, 16, 32)
    specs = []
    for pair in range((count + 1) // 2):
        key = 100000 * seed + offset + pair
        opening = study.go.prior.opening(key, 10, lengths[pair % 3])
        for color in (1, -1):
            specs.append(dict(index=len(specs), key=key, color=color, opponent=pair % 2, opening=opening))
    return specs[:count]


@torch.no_grad()
def games(agent, encoder, head, specs: list[dict], *, collect: bool) -> list[dict]:
    """Play batched independent games; remove finished lanes without moving any other lane's history."""
    result = [dict(**s, moves=[], decisions=[], student_turns=0, student_passes=0) for s in specs]
    boards = [GoBoard(10, komi=5.5) for _ in specs]
    opponents = (HeuristicGoTeacher(), DefensiveGoTeacher())
    active = list(range(len(specs)))
    state = None
    while active:
        x = torch.cat([encoder.encode_board(boards[i]) for i in active])
        latent, state = agent.core.forward_step(x, state=state)
        scores = agent._query_output(latent, state, x).policy_logits
        keep = []
        for lane, i in enumerate(active):
            b, record = boards[i], result[i]
            ply = len(b.move_history)
            if ply < len(record['opening']):
                action = record['opening'][ply]
            elif b.to_play != record['color']:
                action = opponents[record['opponent']].select_move(b)
            else:
                legal = b.legal_moves()
                action = legal[int(scores[lane, legal].argmax())]
                record['student_turns'] += 1
                record['student_passes'] += int(action == b.pass_action)
                if collect:
                    row = {'ply': ply, 'student': action, 'target': None, 'local': [], 'disagree': False}
                    target = tactical.target_group(b)
                    if target:
                        point, moves = target
                        one = slice(lane, lane+1)
                        lane_state = TemporalMQRState(tuple(h[one] for h in state.rings))
                        _, _, _, contents = agent._query_features(latent[one], lane_state, x[one])
                        observed = torch.cat((x[one, :300].reshape(1,3,10,10),
                                              contents.transpose(1,2).reshape(1,8,10,10)), dim=1)
                        evidence = TacticalReader.mark(observed, torch.tensor([point]))
                        work = head(evidence, torch.tensor([moves]), 8)
                        k1, k8 = moves[int(work[0].argmax())], moves[int(work[-1].argmax())]
                        row.update(target=point,local=list(moves),k1=k1,k8=k8,disagree=k1!=k8)
                    record['decisions'].append(row)
            b.play(action)
            if b.game_over:
                record.update(moves=b.move_history.copy(), win=int(b.winner()==record['color']),
                              margin=record['color'] * b.score()['margin_black'])
            else:
                keep.append(lane)
        if len(keep) != len(active):
            state = TemporalMQRState(tuple(h[keep] for h in state.rings))
        active = [active[i] for i in keep]
    return result


def collect_reviews(engine, match: list[dict], *, seed: int, active: bool) -> list[dict]:
    rows = []
    for record in match:
        rng = random.Random(seed * 1000000 + record['key'] * 2 + (record['color'] == -1))
        selected = teaching.select_reviews(record['decisions'], rng, active=active)
        for row in selected:
            rows.append(dict(teaching.coach(engine, record['moves'], row), game=record['index']))
    return rows


def reviewed_games(agent, enc, head, specs, engine, seed, stage, signature, *, active=False):
    """Reuse completed external reviews only for the exact student, game schedule and study."""
    path = CACHE / f'reviews-{seed}-{stage}.json'
    key = {'study':signature, 'parameters':study.old.parameter_hash(agent), 'specs':specs, 'active':active}
    if path.is_file():
        cached = load(path)
        if cached['key'] == key:
            return cached['result']
    played = games(agent,enc,head,specs,collect=True)
    result = {'games':played, 'reviews':collect_reviews(engine,played,seed=seed,active=active)}
    save(path,{'key':key,'result':result})
    return result


def prepare(seed: int):
    study.go.check_lock()
    p = study.go.DIRECTORY / f'prepared-{seed}.pt'
    saved = torch.load(p, weights_only=True)
    assert saved['source'] == study.go.source_hashes()
    data = {k: study.old.materialize(v) for k, v in load(OUT / f'go15_holdout_{seed}.json')['rows'].items()}
    old = study.old.materialize(saved['data']['a_train'])
    indices = load(OUT / f'go15_online_{seed}.json')['anchor_indices']
    anchor = old.subset(indices)
    buffer = PackedPairReplay(128, seed+1150000)
    for i in range(0, len(old.labels), 2):
        buffer.add_pair(old.subset(slice(i, i+2)))
    identity_file = CACHE / f'identity-prior-{seed}.pt'
    if not identity_file.exists():
        agent, _ = study.build(seed, 'identity')
        prior = torch.load(study.go.DIRECTORY / f'base-{seed}.pt', weights_only=True)
        agent.spatial_skip_heads.load_state_dict(prior['base'])
        learner = OnlineRuleLearner(agent)
        for start in range(0, len(old.labels), 16):
            learner.step(old.subset(slice(start,start+16)))
        study.go.prior.save_torch({'agent':agent.state_dict(), 'parent_hash':fingerprint(p)}, identity_file)
    identity = torch.load(identity_file, weights_only=True)
    assert identity['parent_hash'] == fingerprint(p)
    states = {'orth':saved['models']['spatial'], 'identity':identity['agent']}
    head = TacticalWorkHead().eval()
    work_file = ROOT / 'checkpoints/go15' / f'work-{seed}.pt'
    work = torch.load(work_file, weights_only=True)
    assert work['source'] == [fingerprint(Path(tactical.__file__)), fingerprint(Path(tactical.task.__file__))]
    head.load_state_dict(work['head'])
    return states, head, anchor, buffer, data, {'prior':fingerprint(p), 'work':fingerprint(work_file)}


def initialize(seed, layout, states):
    agent, enc = study.build(seed, 'identity' if layout=='identity' else 'spatial')
    agent.load_state_dict(states[layout])
    # The rule-only study froze the policy-specific readouts. Coaching trains them directly.
    for module in (agent.spatial_skip_heads.placement, agent.spatial_skip_heads.pass_decision, agent.pass_head):
        module.requires_grad_(True)
    return agent.eval(), enc


def evaluations_rows(seed: int) -> dict:
    rows = {}
    for key, file, field in [('ordinary','tactical','test'), ('remote','controls','challenge')]:
        problems = []
        for row in load(OUT/f'go15_{file}_{seed}.json')[field]:
            stones = row['prior']
            prior = GoBoard.from_stones(10, black=[i for i,s in enumerate(stones) if s==1],
                                       white=[i for i,s in enumerate(stones) if s==-1], to_play=row['victim'])
            b = prior.copy()
            b.play(row['target'])
            problems.append(TacticalProblem(prior,b,row['target'],tuple(row['moves']),row['label'],row['depth']))
        rows[key] = problems
    return rows


@torch.no_grad()
def policy_metrics(agent, enc, rows: list[dict]) -> dict:
    output = []
    for start in range(0, len(rows), 16):
        batch = rows[start:start+16]
        scores = teaching.prefix_policy(agent, enc, [r['history'] for r in batch])
        for row, logits in zip(batch,scores):
            legal = row['legal']
            teacher, student = row['teacher'], row['student']
            output.append(dict(pick=legal[int(logits[legal].argmax())], teacher=teacher, student=student,
                gap=float(logits[teacher]-logits[student]), gain=row['gain'],
                teacher_rank=1+int((logits[legal] > logits[teacher]).sum()),
                outside=bool(row['local']) and teacher not in row['local'], local=bool(row['local'])))
    return output


@torch.no_grad()
def evaluate(agent, enc, head, problems, anchor, floors, data, probe, example) -> dict:
    result = {k: study.metrics(study.old.evaluate(agent, batch)) for k,batch in data.items()}
    margins = (2*anchor.labels-1)*queried_logits(history_output(agent,anchor.features),anchor.queries)
    result['floor_violations'] = int((margins < floors-1e-5).sum())
    result['anchor_margins'] = margins.tolist()
    result['probe'] = policy_metrics(agent, enc, probe)
    result['example'] = policy_metrics(agent, enc, [example])[0]
    local = {}
    for name, records in problems.items():
        batch = tactical.pack(TacticalReader(agent, enc),records)
        choices, _ = tactical.predictions(head,batch,1)
        correct = choices == batch[2]
        local[name] = {'correct':int(correct.sum()), 'total':len(correct),
                       'both':int(correct.reshape(-1,2).all(1).sum()) if name=='remote' else None}
    result['local'] = local
    return result


def example_row() -> dict:
    record = load(OUT/'go15_coaching_feasibility_probe.json')
    case = record['illustrative_position']
    sample = next(x for x in record['sample'] if (x['seed'],x['game_index'],x['ply']) ==
                  (case['seed'],case['game_index'],case['ply']))
    trials = {t['gtp']:t['estimated_score_lead_for_original_player'] for t in case['candidate_trials'] if t['budget']==64}
    return dict(history=sample['history'], legal=teaching.replay(sample['history']).legal_moves(),
                student=sample['student'], teacher=sample['teacher_action'],gain=trials['H8']-trials['C10'],
                local=sample['candidates'])


def run(seed: int, binary: Path, weights: Path, directory: Path) -> None:
    torch.set_num_threads(1)
    states, head, anchors, replay_buffer, data, hashes = prepare(seed)
    exam = evaluations_rows(seed)
    example = example_row()
    train_specs = match_specs(seed,'training',16)
    test_specs = match_specs(seed,'match',24)
    probe_specs = match_specs(seed,'probe',4)
    result = {'seed':seed,'source':{p.name:fingerprint(p) for p in (Path(__file__),Path(teaching.__file__),ROOT/'analysis/go16_plan.md')},
              'checkpoints':hashes, 'teacher':{'binary':fingerprint(binary),'weights':fingerprint(weights),
              'threads':1,'root_budget':16,'child_budget':8},'arms':{},'streams':{}}
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)  # The native engine may write a tuning cache in its working directory.
        with SayuriGTPClient(binary, weights, board_size=10,komi=5.5,threads=1,playouts=16,
                             friendly_pass=False, scoring_rule='area',timeout=90) as engine:
            engine.command('sayuri-setoption name resign threshold value 0')
            engine.command('sayuri-setoption name reuse tree value false')
            result['teacher']['version'] = engine.engine_version
            base, enc = initialize(seed,'orth',states)
            signature = {k:result[k] for k in ('source','checkpoints','teacher')}
            probes = reviewed_games(base,enc,head,probe_specs,engine,seed,'probe',signature)
            probe_rows = probes['reviews']
            result['probe_games'], result['probe_rows'] = probes['games'], probe_rows
            for arm in ARMS:
                layout = arm.split('_')[0]
                agent, enc = initialize(seed,layout,states)
                with torch.no_grad():
                    floors = .5*(2*anchors.labels-1)*queried_logits(history_output(agent,anchors.features),anchors.queries)
                assert bool((floors>0).all())
                guard = ReadableBehaviorConstraint(anchors, floors) if arm not in ('orth_replay','orth_frozen','identity_frozen') else None
                learner = teaching.CoachingLearner(agent,enc,guard)
                entry = {'floors':floors.tolist(),'steps':[], 'curve':[],
                         'parameters':sum(p.numel() for p in task_parameters(agent)),
                         'replay_bytes':replay_buffer.tensor_bytes}
                if not arm.endswith('frozen'):
                    own = arm in ('orth_active','orth_random')
                    if own:
                        result['streams'][arm] = []
                    for window in range(4):
                        if own:
                            stream = reviewed_games(agent,enc,head,train_specs[4*window:4*window+4],
                                engine,seed,f'{arm}-{window}',signature,active=arm=='orth_active')
                            rows = stream['reviews']
                            result['streams'][arm].append(stream)
                        else:
                            rows = result['streams']['orth_active'][window]['reviews']
                        before_review = policy_metrics(agent,enc,rows)
                        update = learner.step(rows,replay_buffer.get([2*window,2*window+1]))
                        entry['steps'].append(update)
                        probe_scores = policy_metrics(agent,enc,probe_rows)
                        entry['curve'].append({'feedback':(window+1)*16,'probe':probe_scores,
                                               'train_before':before_review,'train_after':policy_metrics(agent,enc,rows)})
                entry['diagnostics'] = evaluate(agent,enc,head,exam,anchors,floors,data,probe_rows,example)
                entry['games'] = games(agent,enc,head,test_specs,collect=False)
                entry['guard_bytes'] = 0 if guard is None else study.tensor_bytes(guard.normals)
                result['arms'][arm] = entry
                study.go.prior.save_torch({'arm':arm,'seed':seed,'agent':agent.state_dict(),
                                          'source':result['source']},CACHE/f'{arm}-{seed}.pt')
                print(seed,arm,'completed',sum(g['win'] for g in entry['games']),'of',len(test_specs),flush=True)
        os.chdir(ROOT)
    result['seconds'] = time.perf_counter()-start
    save(directory/f'go16_coaching_{seed}.json',result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=list(study.go.SEEDS))
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--sayuri-binary',type=Path)
    parser.add_argument('--sayuri-weights',type=Path)
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    if args.sayuri_binary is None or args.sayuri_weights is None:
        default_binary, default_weights = discover_sayuri_paths()
    binary=(args.sayuri_binary or default_binary).resolve()
    weights=(args.sayuri_weights or default_weights).resolve()
    output=args.output.resolve()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,args.seeds,[binary]*len(args.seeds),[weights]*len(args.seeds),[output]*len(args.seeds)))
