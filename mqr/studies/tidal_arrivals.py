"""Previously unused arrival order evaluation. Written before the first encoding."""
from mqr.studies.tidal_semantic import ITEMS

PACK = (
    ("现在这个设定不用重来。","可以，就这么留着。","维持刚才所指的一方。","这一回不作变更。","别更换参照方。","没有让你改，跟原来的一样。",
     "照上个决定办，不必对调。","我想过换边，决定还是维持。",
     "That side works for me as it is.", "No switch this round.", "Let the choice stand.", "Continue with the side already picked.",
     "Make no edits to the color.", "I haven't changed my mind.", "Use the existing player once more.", "Leave things exactly the way they are."),
    ("选中的和没选的对调。","这回跟另外一家走。","转去相反的阵营。","刚才那方放一放，换边吧。",
     "之前黑的话就白，之前白就黑。","我改口了，颜色要反选。","切到对面选手。","不是让你照旧，选另一种颜色。",
     "Whichever side that is, go across.", "Change the selected color to its opposite.", "I prefer the side you have left out.",
     "Trade Black for White or vice versa.", "Track the other player instead.", "Switch away from the current side.",
     "Give the rival of the selected player a turn.", "Not this one. Pick the remaining color."),
    ("这次请跟白走。","最终我要的颜色为白。","我的意思是盯着白棋那一着。","不要执黑的，选执白的。",
     "对手刚下的白子，靠过去。","黑方是我们，要追另一边。","我不关心之前选谁，给我白的。","改成白子，别听成黑子了。",
     "Reference the last stone that White placed.", "I'd like White please.", "The reference has to be white even if it wasn't.",
     "Only track the opponent. We're playing Black.", "Black was a slip of the tongue. I need White.",
     "Use the side with white stones this time.", "Don't look at Black. Focus on White.", "Keep your eyes on White's move."),
    ("我指定执黑者。","现在一律跟黑方。","请以黑子的位置为参照。","不看白子，盯着黑子。",
     "我想靠近己方刚走的那颗黑棋。","黑棋是咱们的，跟自家走。","不管以前选了谁，我都要黑色。","说黑子，别又认成白的。",
     "Point to the most recent play by Black.", "Black is my choice here.", "I need the result to be Black in all cases.",
     "We have Black. Use our own stone.", "Saying White was an error. Make that Black.",
     "Pick whoever plays the black stones.", "Disregard White. Track Black.", "Set your sights on Black's move."),
)
NEW = tuple(sorted(w for g in PACK for w in g))
assert len(set(NEW) | set(ITEMS)) == len(ITEMS)+64
