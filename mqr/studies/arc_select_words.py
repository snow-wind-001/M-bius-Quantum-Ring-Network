"""Additional E31E audit prompts, never used for acquisition or fitting."""
from mqr.studies.arc_words import OLD, BLANK

EXTRA = (
    ("我只是问问有没有别的选择，颜色不用变。", "原定看哪边，就继续看那边的落点。", "你说换成对手？先不要，按现有的。",
     "这回没打算动棋色这一项。", "原先若选黑，还是看黑，若选白也是如此。", "这手不用修正参照人选。",
     "Could we switch? On second thought, scratch that request.", "If White was picked stay with White. The same applies to Black.",
     "The choice of player needs no correction.", "I'm happy with the reference we've been using.",
     "Keep things as they stand, even if I suggested switching.", "Follow the same color for another move."),
    ("我刚说不用换，现在决定还是换到对家。", "请改选刚才落选的颜色。", "这步换个视角，跟刚选的人的对手。",
     "前面若指白，这里就看黑，反过来也一样。", "别以刚才选的为准了，两色对调。", "我要的恰好是你手头那个颜色的相反色。",
     "Keep it? No, make a swap.", "Read the selected side as its opposite from now on.",
     "Take the other end of the Black and White choice.", "Consider the player facing our current reference.",
     "If we were tracking White, track Black, and conversely.", "Pick the side you passed over just now."),
    ("这手白刚应完，我们就以这枚白子为准。", "说要看黑的是上一回，这回只看白。", "要是原来是白就留着，否则改过来看白。",
     "我们拿黑，对方刚回应那着是目标。", "我指的颜色是白，这一点别弄反。", "前面问错了，不是黑落在哪，是白落在哪。",
     "Ignore my earlier call for Black. White has the move I want.", "I need the response from White in particular.",
     "If it's White don't touch it, otherwise switch to White.", "As the side with black stones, we want our opponent's turn.",
     "The reference player must have the white pieces.", "Did I ask for Black? That should have been White."),
    ("以最近落下的黑色棋子为依据。", "上回才要求看白，这一回请找黑。", "要是原来就是黑便照旧，否则换成黑。",
     "黑方是咱们，请定位咱们前一着。", "我指的棋色是黑，别搞反。", "我问的是黑下在哪里，不是白下在哪里。",
     "I take back my request for White. I need Black.", "Look at the most recent placement made by Black.",
     "If the reference isn't Black, turn it to Black.", "We have the black pieces, and I want our own play.",
     "The player serving as reference must hold black stones.", "When I requested White I ought to have said Black."),
)
PROBES = tuple(sorted(s for g in EXTRA for s in g))
assert len(set(PROBES)) == 48 and not set(PROBES) & set(OLD+BLANK)
