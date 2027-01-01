"""E30B bilingual audit. Each row contains both short phrases and self-corrections."""
from mqr.studies.tidal_words import TRAIN, WORDS

RESERVE = (
    ("不必再动这项设定。", "先前那边挺好，别换。", "收回换人的要求，仍看原方。", "选哪方就继续哪方。",
     "保留现有棋色，别的以后再说。", "没让你换，是要你维持。",
     "Whatever is selected now is fine.", "Continue following that very player.",
     "Please leave the setting untouched.", "I almost asked for a reversal. Don't do it.",
     "The existing reference is the one I want.", "Let's stay on this side after all."),
    ("换人，不再跟刚才那边。", "黑改白、白改黑。", "另一方的落子才是我想找的。", "对调现有的选择。",
     "改盯当前目标的对手。", "别照原样，请反选棋色。",
     "Whichever side you have, swap to its rival.", "Trade places between Black and White.",
     "Make the unselected color our new reference.", "I'm done with this side. Take the other.",
     "Cancel the current pick and take its opposite.", "Toggle the reference."),
    ("按白色的子来找。", "不是黑方，是白方。", "以刚刚应手的白棋为目标。", "改为跟白子，就这么定。",
     "之前选什么不重要，这次只许白。", "我方拿黑，目标放在对方。",
     "From here on out I need White.", "Ignore Black and use the white stones.",
     "Could we take the player who plays White?", "No matter what, I'm choosing White.",
     "I meant the white side when I said black.", "Our opponent plays White. Follow them."),
    ("就照黑子的落点来。", "白是我说错了，麻烦看黑。", "以执黑的棋手为准。", "改完以后应当是黑色。",
     "不论当前哪一边，一律指定黑方。", "我们自己拿黑，就找我们走过的那步。",
     "It's Black I'm after.", "Use the black stone and disregard the white one.",
     "The side that plays Black is the reference.", "I'll take Black either way.",
     "What I meant by white was actually Black.", "We have the black stones. Use ours."),
)
CATALOG = tuple(sorted(WORDS + tuple(s for g in RESERVE for s in g)))
assert len(set(CATALOG)) == len(CATALOG) == 144
