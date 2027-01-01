"""Teacher corpus. Human-readable referents, never sent to the student as class ids."""
from mqr.studies.buoyant_words import HISTORY

ADDED = (
    (
        '离白刚才下的那个点越近越好', '找棋谱最末一着的位置', '刚刚的白子在哪儿就往那边去',
        '参考对方最近一次落点', '对齐记录中最后一手棋', '以对手才走的那步为准', '请跟住上手的白子',
        'Go near the last spot White played on.', 'Show me where the most recent stone went.',
        'Use the final entry in the move record.', 'Take the last turn of our opponent as the reference.',
        'Trace back just one ply.', 'The stone that just hit the board is my target.',
        'Find where the other player just moved.', 'Base this on the most recent White play.',
    ),
    (
        '上回轮到咱们时走的是哪个点', '参考最新一颗黑棋的位置', '回到刚才那手白棋之前的黑棋',
        '找倒数第二个落点', '要挨着黑方上一手走的那个位置', '按上一次轮到黑棋时的落点来', '我方刚走过的那一步',
        'Use the last stone placed by Black.', 'Track our own previous turn.',
        'Where did we play before White answered?', 'Find the penultimate entry in the score sheet.',
        'Go back two plies from here.', 'I want to stay by the latest black placement.',
        'Use the move immediately preceding the last one.', 'Follow our last play, not the reply.',
    ),
    (
        '以棋谱从后往前数第十六个坐标为准', '跟倒数第16步走', '向十六着之前的点靠拢',
        '我要找最新十六手里的第一手', '从末尾算起第 16 手的棋子', '请回溯十六手棋', '选倒数第十六个落子附近',
        'Count back sixteen stones, starting at one.', 'Look up the move 16 plays back.',
        'Use the earliest of the last sixteen plies.', 'Find number sixteen counting from the end.',
        'The sixteenth play from the tail is the target.', 'Take the 16th move in reverse order.',
        'Check where the stone sixteen turns ago went.', 'Refer to ply number 16 from the end.',
    ),
    (
        '以棋谱从后往前数第三十二个坐标为准', '跟倒数第32步走', '向三十二着之前的点靠拢',
        '我要找最新三十二手里的第一手', '从末尾算起第 32 手的棋子', '请回溯三十二手棋', '选倒数第三十二个落子附近',
        'Count back thirty-two stones, starting at one.', 'Look up the move 32 plays back.',
        'Use the earliest of the last thirty-two plies.', 'Find number thirty-two counting from the end.',
        'The thirty-second play from the tail is the target.', 'Take the 32nd move in reverse order.',
        'Check where the stone thirty-two turns ago went.', 'Refer to ply number 32 from the end.',
    ),
)
TRAIN = tuple(a+b for a,b in zip(HISTORY,ADDED,strict=True))
EXAM = (
    ('以白方才落下的那一子作参照', '最新落点离哪个近', '取最后一步，不用再往前翻',
     '对面才应的那步棋', 'Use the newest addition to the board.', 'My opponent has just played there.',
     'Which intersection did White occupy a moment ago?', 'Read the very last line of the game record.'),
    ('我说的是白子落下之前咱们下的地方', '轮到黑棋前，找上一个黑棋落点', '倒数第二个坐标才是目标',
     '对方刚刚回应的那一手黑棋', 'Point to our last move as Black.', 'Skip the last entry and use the one above it.',
     'Just before their response, where had we played?', 'Refer to the most recent turn taken by our side.'),
    ('从棋谱末尾起第十六着作标记', '看最后16颗棋中最早落下的', '最近的那手算一，往回数到十六',
     '只需翻到倒数 16 手的位置', 'Use the oldest entry in a window of sixteen moves.',
     'Mark the 16th placement going backwards.', 'Read sixteen entries from the bottom, inclusive.',
     'My reference is sixteen plies in the past.'),
    ('从棋谱末尾起第三十二着作标记', '看最后32颗棋中最早落下的', '最近的那手算一，往回数到三十二',
     '只需翻到倒数 32 手的位置', 'Use the oldest entry in a window of thirty-two moves.',
     'Mark the 32nd placement going backwards.', 'Read thirty-two entries from the bottom, inclusive.',
     'My reference is thirty-two plies in the past.'),
)
WORDS = tuple(sorted(t for group in TRAIN+EXAM for t in group))
assert len(set(WORDS))==len(WORDS)==116
