"""E26 anonymized, authored appointment edits; labels are for the simulator only."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

SLOTS = ("09:00", "12:00", "15:00")
# Each tuple's first eight are teaching expressions, the next eight are sealed.
MESSAGES = (
    (
        "Keep my current time, please.",
        "我不想改时间了，按原预约吧。",
        "I can't make the proposed change. Leave things as they are.",
        "别替我换，新提的时间不方便。",
        "Thanks for offering, but I'll stick to my booking.",
        "刚才的新安排先别确认，保留现有的。",
        "Actually, don't move me after all.",
        "我还是照原来的时间来。",
        "Please take that other slot off the table. My ride is arranged for the original one.",
        "那个空档留给别人吧，我手上这张预约单不用动。",
        "I was about to agree, but my calendar says no. Leave my appointment alone.",
        "刚说可以调是我看错了，原计划照旧。",
        "On second thought I have no reason to reschedule.",
        "不是让你取消我订好的那个，我是说不要刚给的备选。",
        "My confirmation email has the time I want. No further changes.",
        "先前约定的钟点最合适，您刚查到的就算了。",
    ),
    (
        "Yes, move my appointment to the proposed slot.",
        "就改成你刚才说的时间。",
        "The new time works. Go ahead and change it.",
        "原时间不要了，我选新给的那个。",
        "Please switch me over to the alternative.",
        "刚才提的方案我接受，麻烦重新安排。",
        "I no longer want my current time. Take the offer.",
        "原来的时间赶不上，给我换过去吧。",
        "You can release my reservation once you've put my name in that opening.",
        "刚空出来的那档正合适，手上的预约就作废吧。",
        "Scratch what I said about staying put. I'll take the slot you found.",
        "别再按之前的排了，这次提出来的请帮我定下。",
        "I checked with my supervisor. The move is a yes.",
        "不是要维持现状，您给的替代安排可以落实了。",
        "That replacement suits me down to the ground. Please book it.",
        "我改主意了，还是麻烦您把预约挪到刚给的那个点。",
    ),
    (
        "Choose the earlier of the two times.",
        "两个里面我选早的。",
        "I want the first available time out of those two.",
        "谁排得靠前就定谁。",
        "Please don't give me the later appointment.",
        "现有和新提的比一下，哪个先到就哪个。",
        "I'd rather arrive sooner, whichever slot that is.",
        "不管改不改，尽量早一点。",
        "I need to be done before work. Give me whichever starts first.",
        "我得赶着去接孩子，俩时间里挑钟点小的那个吧。",
        "My day fills up fast. Put me in the slot closer to sunrise.",
        "刚刚说越晚越好那句说反了，越早越好。",
        "Compare the two on the clock and rule out the one that comes second.",
        "后面那档留给别人，排在前面的给我。",
        "I won't wait until the second of those times. Book the first chronologically.",
        "谁先开诊就挂谁，别让我多等。",
    ),
    (
        "Pick the later of the two slots.",
        "两种时间里我想要晚一点的。",
        "Give me whichever of those starts last.",
        "两个选项都行，优先排在后面的。",
        "I don't want the earlier time.",
        "现有的和替代的，哪个更迟就约哪个。",
        "Push it as late in the day as those two allow.",
        "早点我来不了，挑晚的吧。",
        "That morning is packed. Of the two, let me come in as late as possible.",
        "想多睡会儿，两档里钟点大的那一档麻烦给我。",
        "Looking at the clock, please drop whichever would have me there first.",
        "不是说赶早，我的意思是时间越往后越好。",
        "I need the bigger gap after breakfast. Choose the one closer to sunset.",
        "挑两次开诊里较迟的那场，路上能宽裕点。",
        "Whichever appointment would finish my wait sooner is the one I don't want.",
        "按当天先后排序，我要第二档。",
    ),
)
OUT = Path(__file__).resolve().parents[2] / 'analysis/results/sounder_loop_qwen.json'
PLAN = OUT.parents[1] / 'sounder_loop_plan.md'


def digest() -> str:
    return sha256(json.dumps((SLOTS, MESSAGES), ensure_ascii=False).encode()).hexdigest()


def texts() -> list[str]:
    """Qwen only sees independently sorted raw messages."""
    values = sorted(s for row in MESSAGES for s in row)
    if len(set(values)) != 64:
        raise ValueError('Duplicate edit')
    return values
