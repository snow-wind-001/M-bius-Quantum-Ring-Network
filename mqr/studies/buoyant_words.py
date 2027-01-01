"""E27 public bilingual requests for unfiltered, rule-scored moves. Teacher side only."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'analysis/results'
METRICS = (
    ('候选点正交相邻的空点数', '落子以前上下左右有几个空位', '数一数这手棋旁边尚未落子的交叉点',
     'Number of adjacent empty intersections before playing', 'Count vacant neighbours of the candidate',
     'How many of the four surrounding points are empty now?'),
    ('候选点紧挨着多少颗黑子', '看看这个位置四邻的己方棋子数', '落子前直接挨着的黑棋有几颗',
     'Count black stones adjacent to the move', 'Number of our stones next to this point',
     'How many black neighbours touch this intersection?'),
    ('候选点周围直接相邻的白棋数量', '上下左右一共有几颗对方的棋子', '数这个落点落子前贴着的白子',
     'Number of white stones adjacent to this point', 'Count neighbouring opponent stones',
     'How many white stones touch the proposed move right now?'),
    ('落子后新黑棋棋块的气数', '下完后这一串己方棋还有几口气', '提子结束后数新落黑子所在整块的气',
     'Liberties of the resulting black group', 'Count distinct liberties of our chain after playing',
     'How many liberties will the new stone and its connected friends have?'),
    ('落子后新黑棋棋块的子数', '下完后包括新子在内这一串黑棋的大小', '数一数新落子所属的整块己方棋有几颗',
     'Size of the resulting black group', 'Count all connected stones in our new chain including this move',
     'How many black stones will belong to the group we just played into?'),
    ('候选点到最近棋盘边缘的距离', '看这个位置离最近的边线多少格', '数到离落点最近的盘边要走几步',
     'Distance to the nearest board edge', 'Measure the smallest gap to a side of the board',
     'How many grid steps separate the point from the closest border?'),
)
DIRECTIONS = (
    ('我想让它尽可能小', '选数值较低的一手', '以最小值为目标',
     'Minimize the value', 'Choose the smaller result', 'I want as little as possible'),
    ('我想让它尽可能大', '选数值较高的一手', '以最大值为目标',
     'Maximize the value', 'Choose the larger result', 'I want as much as possible'),
)
HISTORY = (
    ('相同时靠近上一步白棋', '同分就往对手刚落子的地方走', '一样时选离最近那手棋更近的点',
     'Break ties towards the last white move', 'If equal, stay close to the move just played',
     'On a draw, favour proximity to the opponent’s latest stone'),
    ('相同时靠近上一步黑棋', '同分就靠近我方上回合的落点', '一样时选离倒数第二手更近的点',
     'Break ties towards the last black move', 'If equal, stay close to our previous move',
     'On a draw, favour proximity to the second most recent stone'),
    ('相同时靠近倒数第十六手', '同分就挨近十六手前的落点', '一样时选离倒数第16手更近的点',
     'Break ties towards the sixteenth most recent move', 'If equal, stay close to the move 16 plies back',
     'On a draw, favour proximity to the 16th stone counting backwards'),
    ('相同时靠近倒数第三十二手', '同分就挨近三十二手前的落点', '一样时选离倒数第32手更近的点',
     'Break ties towards the thirty-second most recent move', 'If equal, stay close to the move 32 plies back',
     'On a draw, favour proximity to the 32nd stone counting backwards'),
)
FIELDS = (METRICS, DIRECTIONS, HISTORY)
WORDS = tuple(sorted(w for field in FIELDS for group in field for w in group))
CACHE = OUT/'buoyant_keys.json'


def signature() -> str:
    return sha256(json.dumps(FIELDS, ensure_ascii=False).encode()).hexdigest()
