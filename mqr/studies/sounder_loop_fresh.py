"""Second set of independent scheduling replies, after E26's first failure."""

from __future__ import annotations

from hashlib import sha256
import json

from mqr.studies.sounder_loop_text import MESSAGES, OUT

FRESH = (
    (
        "I sorted out the clash. We can stick with the slot on my card.",
        "改期申请能撤回吗？原来订的不用换。",
        "My lift can't adjust, so let's not touch the booking.",
        "谢谢您费心查了，但我没法接受这次调整。",
        "Could you leave my calendar entry exactly where it is?",
        "现在这样挺好，不用另作安排。",
        "Sorry, the substitute doesn't suit. I'll be there as scheduled.",
        "本来想挪一下，后来家人说原来的就行。",
    ),
    (
        "Please pencil me into the opening you just mentioned and cross off the other one.",
        "把先前的先退掉，我要刚推荐的。",
        "I'll go with your suggestion instead of what we had.",
        "您说能调的那个点我有空，就这么换吧。",
        "The existing appointment clashes with a meeting. Let's do the new time.",
        "上一条说别调了不算数，帮我改。",
        "I'm happy to take that cancellation in place of my usual slot.",
        "调整后的安排更方便，请更新一下记录。",
    ),
    (
        "If we put both on a timeline I'd take the one on the left.",
        "我想早点办完，帮我取较早的那次。",
        "I need to get in as soon as either opening allows.",
        "比较一下几点开始，别给我较晚的那档。",
        "I'd pick the first appointment of the day between those two.",
        "还是早点儿合适，按先后顺序选前者。",
        "The later slot would leave me stuck. Give me its earlier counterpart.",
        "不必管原约还是新约，早的那个最好。",
    ),
    (
        "I'd like whichever slot gives me more time beforehand.",
        "我想拖后一点，两个里取晚的那次。",
        "I can only attend the second of the two in chronological order.",
        "不方便太早到，请安排较靠后的时间。",
        "Let's use the one further into the day.",
        "先说要最早的，现在改成要最晚的。",
        "Out of these two, the later start is preferable.",
        "把两个时间比一比，离傍晚近的是我的选择。",
    ),
)
WORDS = tuple(a[:8] + b for a, b in zip(MESSAGES, FRESH, strict=True))
CACHE = OUT.with_name('sounder_loop_order.json')
PLAN = CACHE.parents[1] / 'sounder_loop_order_plan.md'


def digest() -> str:
    return sha256(json.dumps(WORDS, ensure_ascii=False).encode()).hexdigest()


def texts() -> list[str]:
    values = sorted(s for row in WORDS for s in row)
    assert len(set(values)) == 64 and not {s for row in FRESH for s in row} & {
        s for row in MESSAGES for s in row
    }
    return values
