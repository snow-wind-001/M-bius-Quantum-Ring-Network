"""Third independent text deck. Grouping and tags for the simulator only."""
from mqr.studies.loom_shift_words import SHIFT
from mqr.studies.loom_words import CARDS

TACTIC = (
    ('看看刚放下的子连成一块后气还剩多少', '新棋串直接接触的空点有几个', '这块新黑棋可以喘气的地方有多少',
     'liberty count after joining our stones', 'empty points directly adjacent to the chain just formed',
     'remaining liberties of the chain containing the added stone'),
    ('我在意的是新连成的这块黑棋的子数', '数数新下子所在的整块棋有多大', '下完这一子后同一串里黑子共有多少',
     'how many stones make up the chain we just played in', 'connected friendly group size after our turn',
     'stone count for the new string including the move'),
    ('看候选点离最近一边相差几路', '沿最短方向走到棋盘外沿的路数', '离此处最近的一条盘边和此处的距离',
     'shortest gap to the side of the Go board', 'steps separating a play from its closest boundary',
     'minimum spacing between this point and a board border'),
    ('数一下落子点四邻里白子的数目', '与新子正好挨着的白子有多少', '在这个位置横竖相接的对方白棋有几颗',
     'adjacent white stone count at that spot', 'how many white opponents are next to the intersection',
     'white stones touching the play in the four cardinal directions'),
    ('看这一带原先黑棋的密度', '算一算交叉点周围一圈的黑色棋子', '周边黑子在这块区域有多密集',
     'nearby concentration of stones of our color black', 'how crowded this area is with our own black stones',
     'local density of black stones around a candidate'),
    ('离棋盘几何中心的实际距离', '这一手距整块棋盘的中心有多远', '把盘心和候选点相连看线段长度',
     'straight line distance from here to the board center', 'how far this play lies from the middle of the grid',
     'the distance between a proposed move and the center of this board'),
)
HISTORY = tuple((
    f'最近的第{cn}手落在哪里', f'往前追溯{cn}手看下子的位置', f'倒着查到第{cn}手棋的坐标',
    f'the location {en} plays ago', f'look back {en} moves in the record',
    f'find where we were {en} turns back') for cn,en in
    (('一','one'),('二','two'),('四','four'),('八','eight'),('十六','sixteen'),('三十二','thirty-two')))
DECK = tuple(sorted(v for group in TACTIC+HISTORY for v in group))
assert len(set(DECK))==72 and not set(DECK).intersection(CARDS+SHIFT)
assert not any(ch.isdigit() for v in DECK for ch in v)
