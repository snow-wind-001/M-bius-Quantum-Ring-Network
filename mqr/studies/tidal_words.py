"""The teacher's bilingual revision corpus. Every request has two possible incoming states."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analysis/results'
TRAIN = (
    (
        "先别动，保留我选的颜色。", "就看之前指定的那一方。", "目标照旧。", "维持原来参照的棋色。",
        "刚说要换，我又想了想，还是不换。", "别改成另一边。", "上一版的颜色是对的。", "原定黑就黑，原定白就白。",
        "Leave my choice alone.", "The current target color still stands.", "No change, please.",
        "Stick with the side we have.", "Ignore my suggestion to switch. Keep it.",
        "Stay with the selected player.", "Do not move to the other side.", "The color is already right.",
    ),
    (
        "换成另一方。", "把选中的棋色反过来。", "黑白互换一下。", "我改主意了，选没选的那个颜色。",
        "原本是白就看黑，是黑就看白。", "现在的那方不要了，看对手。", "别保持原样，切换。", "请改看另一家的落点。",
        "Switch to the other color.", "Flip the selected player.", "Invert my choice.",
        "If it's Black use White, otherwise Black.", "Use the opponent of whoever is selected.",
        "Change sides now.", "Don't keep the current color, swap it.", "Pick the other one instead.",
    ),
    (
        "我想看白棋。", "之前不管选的谁，现在跟白方。", "指定白子作参照。", "选白，不要黑。",
        "我们执黑，我要看对方。", "不用管上一条，改为白色。", "黑方不合适，就看白。", "固定到白方最近一次落点。",
        "Select White.", "Track the player with the white stones.", "I want White regardless of the current color.",
        "Use the last white move.", "Choose White, not Black.", "We play Black. Pick our opponent.",
        "I'm ruling Black out. Set it to White.", "Set the reference to the white side.",
    ),
    (
        "看黑方即可。", "选定黑棋，不管前面怎么说的。", "指定黑的那一方。", "我要黑子，不选白子。",
        "我们执黑，就看我们自己。", "前面作废，锁定黑色。", "别用白，黑才对。", "找上一次黑方落子的位置。",
        "Use Black.", "Select the black stones as the reference.", "Make it Black in either case.",
        "Follow the latest black play.", "The color should be Black, not White.", "We are Black. Follow our side.",
        "Drop White and choose Black.", "Lock in the black player.",
    ),
)
BLIND = (
    ("没有调整，照你手头那版继续。", "刚刚说的换色不算，按原色。", "沿用现有选择。", "既不换人也不改色。",
     "I withdraw the change. Go with what you had.", "Same side as before, thanks.",
     "Retain the present selection.", "You got the color right the first time."),
    ("别盯着这一方了，换他对家。", "颜色选反了，请纠正。", "把刚选的从黑改白或从白改黑。", "改用剩下那种棋子。",
     "Reverse the color currently in effect.", "Give me whichever player isn't selected.",
     "Black should become White and White should become Black.", "On second thought, take the opposite side."),
    ("黑子就算了，请给我对面那颗白的。", "我只认白色棋子。", "我执黑，跟对面走的那手。", "要的是白，前面说成黑是口误。",
     "I said Black by mistake. I meant White.", "Only the white player matters this time.",
     "Could you focus on White's last placement?", "We're playing Black, and I want the rival's move."),
    ("白的不考虑，给我挑黑的。", "这次就认黑子。", "咱们拿黑，看咱们的那一手。", "我先前提到白是说错了，应为黑。",
     "Forget what I said about White. Go for Black.", "Only the black player counts here.",
     "Please point to the most recent black placement.", "We're the ones holding Black. Focus on our move."),
)
WORDS = tuple(sorted(w for g in TRAIN + BLIND for w in g))
INDEX = {s: i for i, s in enumerate(WORDS)}
assert len(INDEX) == 96
CORPUS = sha256(json.dumps((TRAIN, BLIND), ensure_ascii=False).encode()).hexdigest()


def apply_op(color: int, operation: int) -> int:
    """0 is White, 1 is Black. The four unary Boolean maps are private to the teacher."""
    return (color, 1-color, 0, 1)[operation]
