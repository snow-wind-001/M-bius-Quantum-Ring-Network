"""Additional evaluation phrases, distinct from the development probes."""
UNSEEN = (
    ('轮到我们了，先看刚刚那颗白子', '白最后下在哪个交叉点', '拿刚走完的这步作参考', '往回只看一手就行',
     'Go by the spot White chose on the preceding turn.', 'Start with the last move on file.',
     'Our rival just put a stone down. Use its location.', 'Take the entry at the very bottom of the list.'),
    ('才下的白棋别算，往上再找一条', '以黑棋最近走过的一步作比较', '上一次执黑落在哪里', '取记录末尾往前一格的那手',
     'Look for the stone we put down on our last turn.', 'Take the next to last placement.',
     'Where had Black just played when White moved?', 'Find the location two moves back, counting both sides.'),
    ('取棋谱尾部十六手的首着', '这回得从后面找第16个位置', '把最近那子记作一，找到第十六子',
     '查一下十六手以前落在哪儿了', 'From the latest stone count back to the sixteenth.',
     'The first in the last block of 16 plays.', 'Use play number sixteen when read bottom up.',
     'Set the marker sixteen moves back including both sides.'),
    ('取棋谱尾部三十二手的首着', '这回得从后面找第32个位置', '把最近那子记作一，找到第三十二子',
     '查一下三十二手以前落在哪儿了', 'From the latest stone count back to the thirty-second.',
     'The first in the last block of 32 plays.', 'Use play number thirty-two when read bottom up.',
     'Set the marker thirty-two moves back including both sides.'),
)
