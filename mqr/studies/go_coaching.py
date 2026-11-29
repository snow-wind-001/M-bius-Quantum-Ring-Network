"""Whole-board sparse coaching for the spatial Go ring, with pre-feedback decisions."""
from __future__ import annotations

import copy
import random
import re
import time
from typing import Sequence

import torch
from torch.nn import functional as F

from mqr.go import GoBoard, color_name, gtp_to_action
from mqr.go_cone import project_halfspaces
from mqr.go_feasible import ReadableBehaviorConstraint
from mqr.go_memory import GoHistoryEncoder
from mqr.go_readable import ReadableGoAgent
from mqr.go_research import (RuleBatch, history_output, parameter_vector, queried_logits,
                             set_parameter_vector, task_parameters)
from mqr.sayuri import SayuriGTPClient
from mqr.temporal import TemporalMQRState


def replay(moves: Sequence[int]) -> GoBoard:
    """Replay a 10×10 game prefix with situational-superko history intact."""
    board = GoBoard(10, komi=5.5)
    for move in moves:
        board.play(move)
    return board


def select_reviews(decisions: list[dict], rng: random.Random, *, active: bool) -> list[dict]:
    """Choose four different pre-feedback plies. At most two are reserved for disagreement."""
    if len(decisions) < 4:
        raise ValueError('A completed teaching game needs at least four student decisions')
    disagreements = [i for i, row in enumerate(decisions) if row['disagree']]
    selected = rng.sample(disagreements, min(2, len(disagreements))) if active else []
    others = [i for i in range(len(decisions)) if i not in selected]
    selected.extend(rng.sample(others, 4 - len(selected)))
    return [decisions[i] for i in sorted(selected)]


def parse_analysis(reply: str, size: int) -> dict:
    """Read the final native Sayuri frame; keep pass and resignation distinct."""
    frames = [line for line in reply.splitlines() if line.startswith('info move null ')]
    plays = [line.split()[1] for line in reply.splitlines() if line.startswith('play ')]
    if not frames and reply.strip().lower() == 'play pass':
        return {'action':size*size, 'root_visits':None, 'score_lead':None, 'children':[]}
    if not frames or len(plays) != 1 or plays[0].lower() == 'resign':
        raise ValueError(f'Expected a scored, non-resignation analysis frame: {reply[-240:]}')
    items = re.split(r'\binfo move ', frames[-1])[1:]
    root = items[0].split()
    children = []
    for text in items[1:]:
        fields = text.split()
        pv = fields[fields.index('pv') + 1:]
        children.append({'move': gtp_to_action(fields[0], size), 'visits': int(fields[fields.index('visits') + 1]),
                         'pv': [gtp_to_action(move, size) for move in pv]})
    return {'action': gtp_to_action(plays[0], size), 'root_visits': int(root[root.index('visits') + 1]),
            'score_lead': float(root[root.index('scorelead') + 1]), 'children': children}


def engine_search(engine: SayuriGTPClient, board: GoBoard, budget: int) -> dict:
    """Evaluate from the current player, or exactly score an already finished game."""
    if board.game_over:
        return {'action': None, 'root_visits': 0, 'score_lead': board.to_play * board.score()['margin_black'],
                'children': [], 'budget': 0, 'terminal': True}
    engine.sync_board(board)
    response = engine.command(f'sayuri-genmove_analyze {color_name(board.to_play)} interval 0 reuse false playouts {budget}')
    result = parse_analysis(response, board.size)
    if not board.is_legal(result['action']):
        raise ValueError('Teacher suggested a move outside the local legal set')
    return dict(result, budget=budget, terminal=False)


def coach(engine: SayuriGTPClient, moves: list[int], decision: dict) -> dict:
    """Review an already committed student move using independent, same-budget child searches."""
    start = time.perf_counter()
    ply = decision['ply']
    student = decision['student']
    if moves[ply] != student:
        raise ValueError('Feedback may only refer to the move that was actually played')
    board = replay(moves[:ply])
    legal = board.legal_moves()
    root = engine_search(engine, board, 16)
    teacher = root['action']
    branches = {}
    for action in dict.fromkeys([teacher, student]):
        child = board.copy()
        child.play(action)
        branches[str(action)] = engine_search(engine, child, 8)
    student_score, teacher_score = (branches[str(a)]['score_lead'] for a in (student, teacher))
    gain = None
    if teacher == student:
        gain = 0.
    elif student_score is not None and teacher_score is not None:
        gain = student_score - teacher_score
    searches = [root, *branches.values()]
    return dict(decision, history=moves[:ply], legal=legal, teacher=teacher, root=root, branches=branches,
                gain=gain, calls=sum(not s['terminal'] for s in searches),
                simulations=sum(s['budget'] for s in searches), visits=sum(s['root_visits'] or 0 for s in searches),
                unreported_visits=sum(s['root_visits'] is None for s in searches),
                seconds=time.perf_counter()-start)


def prefix_policy(agent: ReadableGoAgent, encoder: GoHistoryEncoder, histories: Sequence[Sequence[int]],
                  *, credit: int = 16) -> torch.Tensor:
    """Score all 101 actions at each true prefix end, with credit through the last observations."""
    if not histories or credit < 1:
        raise ValueError('Need at least one prefix and positive credit')
    lengths = torch.tensor([len(moves) + 1 for moves in histories])
    length = int(lengths.max())
    xs = next(agent.parameters()).new_zeros(length, len(histories), agent.input_dim)
    for col, moves in enumerate(histories):
        board = GoBoard(10, komi=5.5)
        offset = length - len(moves) - 1
        xs[offset, col] = encoder.encode_board(board)[0]
        for step, move in enumerate(moves, 1):
            board.play(move)
            xs[offset + step, col] = encoder.encode_board(board)[0]
    state = None
    use_grad = torch.is_grad_enabled()
    for t, x in enumerate(xs):
        with torch.set_grad_enabled(use_grad and t >= length - credit):
            _, state = agent.core.forward_step(x, state=state)
            valid = (lengths >= length - t).to(x.device)[:, None]
            if not bool(valid.all()):
                state = TemporalMQRState(tuple(h * valid for h in state.rings))
    return agent.readout_state(state, features=xs[-1]).policy_logits


def coaching_loss(scores: torch.Tensor, rows: list[dict]) -> tuple[torch.Tensor, dict]:
    """Fit legal root visits and reliable teacher/student preferences [B,101]."""
    if len(rows) != len(scores):
        raise ValueError('Coaching rows and score rows must match')
    target = torch.zeros_like(scores)
    legal = torch.zeros_like(scores, dtype=torch.bool)
    for i, row in enumerate(rows):
        legal[i, row['legal']] = True
        for child in row['root']['children']:
            if child['move'] in row['legal']:
                target[i, child['move']] += child['visits']
        if not target[i].any():
            target[i, row['teacher']] = 1
    target /= target.sum(1, keepdim=True)
    index = torch.arange(len(rows), device=scores.device)
    student = [row['student'] for row in rows]
    teacher = [row['teacher'] for row in rows]
    gap = scores[index, teacher] - scores[index, student]
    gain = scores.new_tensor([0. if row['gain'] is None else row['gain'] for row in rows])
    same = torch.tensor(student, device=scores.device) == torch.tensor(teacher, device=scores.device)
    weight = ((gain - 1.) / 3.).clamp(0, 1)
    distill_weight = torch.where(same, 1., weight)
    logp = scores.masked_fill(~legal, -torch.inf).log_softmax(1).masked_fill(~legal, 0)
    soft_loss = -(target * logp).sum(1)
    loss = (distill_weight * soft_loss + .5 * weight * F.softplus(-gap)).mean()
    return loss, {'teacher_agreements': int(same.sum()), 'qualified': int((gain > 1).sum()),
                  'effective_weight': float(distill_weight.sum().detach())}


class CoachingLearner:
    """One Adam proposal per 16 real reviews, with optional current-parameter margin protection."""
    def __init__(self, agent: ReadableGoAgent, encoder: GoHistoryEncoder, guard: ReadableBehaviorConstraint | None,
                 *, lr: float = .002, max_step: float = .35) -> None:
        self.agent, self.encoder, self.guard = agent, encoder, guard
        self.optimizer = torch.optim.Adam(task_parameters(agent), lr=lr)
        self.max_step, self.updates = max_step, 0

    def step(self, rows: list[dict], replay_batch: RuleBatch) -> dict:
        """Combine 16 teaching positions and four old labels; verify the actual finite step."""
        if len(rows) != 16 or len(replay_batch.labels) != 4:
            raise ValueError('A coaching update requires 16 new reviews and four old labels')
        start = time.perf_counter()
        scores = prefix_policy(self.agent, self.encoder, [r['history'] for r in rows])
        new_loss, info = coaching_loss(scores, rows)
        old = queried_logits(history_output(self.agent, replay_batch.features), replay_batch.queries)
        loss = new_loss + .25 * F.binary_cross_entropy_with_logits(old, replay_batch.labels.to(old))
        before = parameter_vector(self.agent)
        moments = copy.deepcopy(self.optimizer.state_dict())
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        raw = parameter_vector(self.agent) - before
        set_parameter_vector(self.agent, before)
        if not bool(torch.isfinite(raw).all()):
            self.optimizer.load_state_dict(moments)
            raise ValueError('Non-finite Adam step')
        raw_norm = float(raw.norm())
        raw *= min(1., self.max_step / max(raw_norm, 1e-30))
        c = self.guard
        active = backtracks = raw_violations = 0
        if c is None:
            delta = raw
        else:
            c.refresh(self.agent, self.updates)
            with torch.no_grad():
                margins = c.margins(self.agent)
                if not bool((margins >= c.floors - 1e-5).all()):
                    raise RuntimeError('Starting state violates a protected behavior floor')
                bounds = -.5 * (margins - c.floors).clamp_min(0)
                delta = torch.zeros_like(raw)
                try:
                    set_parameter_vector(self.agent, before + raw)
                    raw_violations = int((c.margins(self.agent) < c.floors - 1e-5).sum())
                    for backtracks in range(9):
                        trial, audit = project_halfspaces(raw * .5 ** backtracks, c.normals, bounds)
                        active = max(active, audit['active'])
                        if not audit['converged']:
                            continue
                        set_parameter_vector(self.agent, before + trial)
                        if bool((c.margins(self.agent) >= c.floors - 1e-5).all()):
                            delta = trial
                            break
                finally:
                    set_parameter_vector(self.agent, before)
        set_parameter_vector(self.agent, before + delta)
        step_norm = float((parameter_vector(self.agent)-before).norm())
        if step_norm:
            self.agent.online_parameter_version += 1
        else:
            self.optimizer.load_state_dict(moments)
        self.updates += 1
        return dict(info, feedback=len(rows), replay_reads=4, loss=float(loss.detach()), raw_norm=raw_norm,
                    step_norm=step_norm, accepted=bool(step_norm), active=active, backtracks=backtracks,
                    raw_violations=raw_violations, seconds=time.perf_counter()-start)
