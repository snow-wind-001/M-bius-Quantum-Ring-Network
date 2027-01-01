"""Unseen text for the instrument and history channel test. No Arabic numeral in a prompt."""
from mqr.studies.loom_words import CARDS

NEW_BOARD = (
    ('新下的那串棋有几口气', '这块棋落定后还能从几处出气', '提完子后新落的子所在棋串的气',
     'how many liberties remain for our chain', 'count the empty neighbors of the connected new group',
     'room for the group to breathe once the move is played'),
    ('连上新子以后这一串有多少颗', '这手下完和它连在一起的黑子总数', '把落的那颗算在内，新棋块共有几子',
     'total stones linked to this play including itself', 'how large our newly formed chain becomes',
     'number of black stones in the connected group containing our new move'),
    ('由这个点走到最靠近的盘边需要几步', '落子位置相隔最近一条边线多远', '与周围四条边的最小间距',
     'how far the closest border lies', 'minimum distance from this move to an edge',
     'the gap from this position to the nearest side'),
    ('落点上下左右紧挨多少颗白子', '白方与此点直接相邻的棋子总数', '这个交叉点和几个白子有接触',
     'how many white stones directly touch this point', 'number of opposing stones sharing an edge with the play',
     'white neighbors one grid step away'),
    ('以此为中心周围一小片里有多少黑子', '这片区域内己方执黑的密集程度', '落子处附近黑方的子力分布',
     'the concentration of nearby black stones', 'how many of our black stones occupy this neighborhood',
     'how dense the friendly stones are locally'),
    ('落子处偏离整张棋盘的正中央多远', '以棋盘的中心为原点看这个点的间距', '离棋盘正中间的直线距离',
     'separation between this play and the board midpoint', 'distance to the central point on the board',
     'how far away the center is from this intersection'),
)
NEW_TIME = tuple((
    f'向前回看{cn}手的那次着点', f'从最近落子算起，倒数第{cn}手', f'棋谱末尾往前第{cn}步的位置',
    f'go back {en} moves from now',f'the stone played {en} moves earlier',
    f'counting backwards by {en} plays') for cn,en in
    (('一','one'),('二','two'),('四','four'),('八','eight'),('十六','sixteen'),('三十二','thirty-two')))
SHIFT = tuple(sorted(w for group in NEW_BOARD+NEW_TIME for w in group))
assert len(set(SHIFT))==72 and not set(SHIFT) & set(CARDS) and not any(c.isdigit() for s in SHIFT for c in s)
