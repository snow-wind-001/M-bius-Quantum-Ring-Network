"""A bounded local capture game and a read-only, recurrent working state for 10x10 Go."""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import nn
from mqr.go import GoBoard


def pursuit(board: GoBoard, target: int, victim: int, remaining: int) -> tuple[int, int]:
    """Return (capture +1, local escape -1, unknown 0; minimum search horizon required by this referee).

    Attack can fill a liberty. Defense can extend, pass or capture a neighboring
    attacking chain in atari. Three liberties count as local escape.
    """
    if board.board[target] != victim:
        return 1, 0
    group, liberties = board._group_and_liberties(board.board, target)
    if len(liberties) >= 3 or board.game_over:
        return -1, 0
    if remaining == 0:
        return 0, 0
    defending = board.to_play == victim
    actions = set(liberties)
    if defending:
        actions.add(board.pass_action)
        for point in group:
            for neighbor in board._neighbors(point):
                if board.board[neighbor] == -victim:
                    _, other = board._group_and_liberties(board.board, neighbor)
                    if len(other) == 1:
                        actions.update(other)
    children = []
    for a in sorted(actions):
        if board.is_legal(a):
            child = board.copy()
            child.play(a)
            children.append(pursuit(child,target,victim,remaining-1))
    if not children:
        # The no-action test is reached only with positive search horizon.
        return -1, 1
    preferred = -1 if defending else 1
    lengths = [depth for outcome,depth in children if outcome == preferred]
    if lengths:
        return preferred, 1 + min(lengths)
    if any(outcome == 0 for outcome,_ in children):
        return 0, 0
    return -preferred, 1 + max(depth for _,depth in children)


@dataclass
class TacticalProblem:
    previous: GoBoard
    board: GoBoard
    target: int
    moves: tuple[int, int]
    label: int
    depth: int


def classify(board: GoBoard, target: int, moves: tuple[int,int], horizon: int = 9):
    outcomes = []
    for action in moves:
        if not board.is_legal(action):
            return None
        child = board.copy()
        child.play(action)
        outcomes.append(pursuit(child,target,board.board[target],horizon-1))
    if {r for r,_ in outcomes} != {1,-1}:
        return None
    return next(i for i,(r,_) in enumerate(outcomes) if r==1), 1+max(d for _,d in outcomes)


def problems(count: int, rng: random.Random, seen: set) -> list[TacticalProblem]:
    """Unique relative-color diagrams; each actual last move places the queried stone."""
    result = []
    for _ in range(200 * count):
        target = rng.randrange(100)
        victim = rng.choice((-1,1))
        board = GoBoard(10)
        neighbors = list(board._neighbors(target))
        fixed = set(rng.sample(neighbors,len(neighbors)-2))
        black,white = set(),set()
        allies,opponents = (black,white) if victim==1 else (white,black)
        opponents.update(fixed)
        density = rng.uniform(.10,.32)
        for i in range(100):
            if i==target or i in neighbors:
                continue
            v = rng.random()
            if v < density:
                opponents.add(i)
            elif v < density+.08:
                allies.add(i)
        prior = GoBoard.from_stones(10,black=black,white=white,to_play=victim)
        # Reject dead setup chains; no impossible zero-liberty group in the visible diagram.
        visited = set()
        for p in black | white:
            if p not in visited:
                group,libs = prior._group_and_liberties(prior.board,p)
                if not libs:
                    break
                visited.update(group)
        else:
            if not prior.is_legal(target):
                continue
            board = prior.copy()
            if board.play(target).captures:
                continue
            _,libs = board._group_and_liberties(board.board,target)
            if len(libs)!=2:
                continue
            key = (tuple(victim*c for c in board.board),target)
            if key in seen:
                continue
            moves = tuple(sorted(libs))
            verified = classify(board,target,moves)
            if verified is None:
                continue
            label,depth = verified
            # Alternate label slots exactly, independently of the winning move's coordinate.
            if label != len(result)%2:
                moves = moves[::-1]
                label = 1-label
            result.append(TacticalProblem(prior,board,target,moves,label,depth))
            seen.add(key)
            if len(result)==count:
                return result
    raise RuntimeError("insufficient verified capture problems")


class TacticalWorkHead(nn.Module):
    """Rank two legal candidates from immutable [B,12,10,10] evidence at depth K."""
    def __init__(self, mode: str = "shared", width: int = 16, max_depth: int = 8):
        super().__init__()
        if mode not in ("shared","untied","attention"):
            raise ValueError("unsupported work head")
        self.mode, self.max_depth = mode,max_depth
        self.input = nn.Conv2d(12,width,1)
        self.blocks = nn.ModuleList(nn.Conv2d(width,width,3,padding=1)
                                    for _ in range(max_depth if mode=="untied" else 1))
        if mode=="attention":
            self.attention = nn.MultiheadAttention(width,2,batch_first=True)
            self.norm = nn.LayerNorm(width)
        self.score = nn.Conv2d(width,1,1)

    def forward(self, evidence: torch.Tensor, moves: torch.Tensor, depth: int = 1):
        """Return per-iteration candidate scores; initialize fresh work for each decision."""
        if not 1<=depth<=self.max_depth:
            raise ValueError("invalid thinking depth")
        context = self.input(evidence)
        state = torch.zeros_like(context)
        scores = []
        for k in range(depth):
            joint = state+context
            update = self.blocks[k if self.mode=="untied" else 0](joint)
            if self.mode=="attention":
                tokens = self.norm(joint.flatten(2).transpose(1,2))
                attended,_ = self.attention(tokens,tokens,tokens,need_weights=False)
                update = update+attended.transpose(1,2).reshape_as(update)
            state = .5*state+torch.tanh(update)
            scores.append(self.score(state).flatten(1).gather(1,moves))
        return scores


class TacticalReader:
    """Write each board once. Reuse its query content for any target or thinking depth."""
    def __init__(self, agent, encoder):
        self.agent,self.encoder = agent,encoder

    @torch.no_grad()
    def observe(self, boards: list[GoBoard], state=None):
        features = torch.cat([self.encoder.encode_board(b) for b in boards])
        latent,state = self.agent.core.forward_step(features,state=state)
        _,_,_,content = self.agent._query_features(latent,state,features)
        points = features[:,:300].reshape(-1,3,10,10)
        return torch.cat((points,content.transpose(1,2).reshape(-1,8,10,10)),dim=1),state

    @staticmethod
    def mark(observed: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        marks = observed.new_zeros(len(targets),100)
        marks.scatter_(1,targets[:,None],1)
        return torch.cat((observed,marks.reshape(-1,1,10,10)),dim=1)
