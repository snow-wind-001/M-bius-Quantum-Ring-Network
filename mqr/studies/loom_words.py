"""Simulator-only meanings. Encoder and student see individual phrases, never these groups."""
from hashlib import sha256

BOARD = (
    ('这手落下后自己还有多少气', '新棋串的自由度', '数一数下完的气', 'liberties of the new stone',
     'breathing room after placement', 'how many liberties the resulting chain has'),
    ('这一步连起来的己方棋子数', '落子后所属棋块的大小', '黑棋新连成一串的规模',
     'size of the resulting group', 'count connected friendly stones', 'length of the new black chain'),
    ('这个点离最近的边有多远', '落点的边线距离', '与棋盘边缘的间距',
     'distance to the closest edge', 'separation from the side of the board', 'closeness to a boundary'),
    ('相邻的白棋有几枚', '白子紧挨这个点的数量', '接触的对手棋子数',
     'number of adjacent white stones', 'direct contact with enemy stones', 'opponents right next to the move'),
    ('这一带有多少自己人', '周围一定范围内的黑子数', '附近的己方棋子密度',
     'friendly stones in the vicinity', 'nearby black stones', 'local density of our own pieces'),
    ('这一步距天元有多远', '落点离棋盘中心的距离', '和正中间相隔多远',
     'distance to the middle of the board', 'how central the move is', 'closeness to the center'),
)
LAGS = (1,2,4,8,16,32)
TIME = tuple((
    f'倒数第{n}手的位置', f'与{n}手前那颗子的间隔', f'往前数{n}步的落点',
    f'the point played {n} moves ago', f'distance from move number {n} counting back',
    f'placement {n} steps back from now') for n in LAGS)
CARDS = tuple(sorted(w for g in BOARD+TIME for w in g))
UNRELATED = ('了解情况', '棋盘', '继续', '请看这里', 'What do you see?', 'A position in Go', 'Look here', 'Next')
assert len(set(CARDS)) == len(CARDS) == 72


def key(word: str) -> str:
    return sha256(word.encode()).hexdigest()
