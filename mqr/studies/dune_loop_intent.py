"""Independent utterances for a secondary, post-E28A mechanistic probe."""

from __future__ import annotations

from hashlib import sha256
import json

from mqr.studies.dune_loop import TEXTS, word, OUT as SOURCE

ALT = (
    (
        "Let's leave the time on my appointment card unchanged.",
        "不用换，按我之前确认过的时间就行。",
        "Please pass on that alternative. I'm sticking with our original agreement.",
        "别改动系统里现有的预约，我照常去。",
        "My plans haven't changed. Keep the existing slot for me.",
        "你提的那档我不方便参加，照老时间走吧。",
        "Thanks for checking. No rescheduling for me today.",
        "刚才说改时间是我弄错了，请别换。",
    ),
    (
        "I'll take the offered time in place of my current booking.",
        "刚才您问要不要挪，我的回答是要的。",
        "Please make the switch after all. My driver can do the new time.",
        "不要原来约好的那个了，我想用你刚找到的空位。",
        "That suggestion works better. Replace my old appointment with it.",
        "有劳您帮我换一下，就定新提的那次。",
        "Ignore my earlier hesitation. I agree to the move.",
        "新安排我可以接受，替我改过去吧。",
    ),
    (
        "I have to be elsewhere afterwards. The sooner time of these two, please.",
        "我一会儿还有别的事，帮我约这两个里偏早的那场。",
        "I'll settle on the one that happens first by the clock.",
        "后面那个来不及了，麻烦挑时间更早的。",
        "I can't use the later slot. Set me up for the earlier one.",
        "说晚点的那句撤回，改成尽快，哪个早就约哪个。",
        "My priority is an early start. Pick the earlier option.",
        "请在原约和备选之间选最早的钟点。",
    ),
    (
        "Don't schedule me at the earlier of those two times.",
        "别选早的，我得等人，晚的那一档吧。",
        "Take the slot nearer the end of the day.",
        "帮我尽量往后排，这两档取比较晚的。",
        "I want some extra time to get there. Pick whichever starts later.",
        "时间靠前的那次我不考虑了，请安排较后的。",
        "Can we go with the later appointment instead of the earlier one?",
        "之前说过想赶早，现在希望选晚一点的那个。",
    ),
)
OUT = SOURCE.with_name('dune_loop_intent.json')
PLAN = OUT.parents[1] / 'dune_loop_intent_plan.md'


def replace_test() -> list[str]:
    x = list(TEXTS)
    for op, group in enumerate(ALT):
        for j, text in enumerate(group):
            assert text not in TEXTS
            x[word(2, op, j)] = text
    assert len(set(x)) == 96
    return x


def signature() -> str:
    return sha256(json.dumps(replace_test(), ensure_ascii=False).encode()).hexdigest()
