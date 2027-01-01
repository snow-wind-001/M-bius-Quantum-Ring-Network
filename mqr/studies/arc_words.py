"""E31 exam. Private labels stay with the evaluator, including on revisits."""
from mqr.studies.tidal_arrivals import NEW
from mqr.studies.tidal_semantic import ITEMS

EXAM = (
    ("方向没选错，继续就行。", "我想了一下，不用调换双方。", "颜色这项保持现状。", "谁也不用替换。",
     "不要理会我刚才的改动建议，照旧。", "目前参照的是哪方，接下来还参照哪方。", "不用改主意，照原定的来。", "换边的事先算了。",
     "Our choice is fine for now.", "No reason to change players.", "Keep following whoever you had in mind.",
     "I take the request to swap back. Leave it alone.", "That color works. Carry on.", "Hold the selection steady.",
     "Let's not switch after all.", "The side to follow hasn't changed."),
    ("颜色弄颠倒了，翻过来。", "现在换个阵营看。", "黑白两边互相对换。", "从刚指定的棋手切到他的对手。",
     "请把两种颜色调个个儿。", "先前指谁，这回就指另一位。", "两边只能选一个，我要之前没选的。", "刚才跟黑就跟白，反之亦然。",
     "Reverse your choice of player.", "Switch the reference to that player's opponent.",
     "Between the two colors choose the one you didn't pick.", "Do the reverse of what we had selected.",
     "White in place of Black and Black in place of White.", "Go over to the opposing camp.",
     "I want to change teams.", "The color we had was backwards. Flip it."),
    ("只考虑执白的选手。", "黑色不对，参照白色。", "我说白子，没说黑子。", "盯紧刚应手的那颗白子。",
     "我的棋是黑的，想看对手刚才落在哪。", "把参照棋色设成白的。", "先前怎么选都行，此刻我要白。", "别再找黑，改用白方。",
     "Find where the white stone landed.", "I'd go with the player in charge of White.", "Set the color to white unconditionally.",
     "I didn't say Black. It should be White.", "As Black, we need the opponent's latest move.",
     "Our target is the white player now.", "Please take White as your point of reference.", "I want the white one either way."),
    ("只管执黑那个人。", "白色不合要求，改以黑色为准。", "说的是黑子啊，不是白的。", "找刚走过的那颗黑棋。",
     "我们这边执黑，看看自己上手的位置。", "最终确定参考颜色为黑。", "无论原来怎么设，现在跟黑。", "别再跟白了，要黑方。",
     "Find the landing point of the black stone.", "I choose the person playing Black.", "Black is the reference irrespective of the last choice.",
     "White was a misunderstanding. Black please.", "We hold Black. Look up our last play.",
     "Focus on the black side for this one.", "Take Black as our landmark.", "It's got to be the black one in any event."),
)
OLD = ITEMS + NEW
BLANK = tuple(sorted(w for group in EXAM for w in group))
assert len(set(OLD + BLANK)) == len(OLD) + 64
