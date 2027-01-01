"""E24. Public bilingual stimuli and frozen, label-free Qwen semantic key lookup."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TEXTS = (
    (
        "How can I get a crisp crust on a homemade loaf?",
        "发酵的面团烤出来总是不够松软。",
        "I want to make baguettes in my kitchen.",
        "全麦吐司出炉后中间塌了。",
        "My sourdough starter smells sharp and won't rise.",
        "做法棍要不要在烤箱里制造蒸汽？",
        "When should I knead the dough for tomorrow's rolls?",
        "想学习用天然酵母做欧包。",
        "Tell me why the crumb inside my rye bread is so dense.",
        "怎么让早餐的小餐包表面金黄？",
    ),
    (
        "I need to tune my violin before the recital.",
        "明天排练前得给小提琴换一根弦。",
        "My bow squeaks when I play the high notes.",
        "独奏时左手揉弦怎么练才自然？",
        "Which fingering should I use for the concerto?",
        "琴桥歪了，拉出来的声音也跑调了。",
        "I lost my place in the string quartet's sheet music.",
        "乐团首席要带着大家先对准标准音。",
        "The conductor wants the strings to play more softly.",
        "给弓毛擦多少松香才合适？",
    ),
    (
        "Can we see the rings of Saturn from our backyard?",
        "今晚用望远镜能看到木星的卫星吗？",
        "Where should I aim my telescope for the lunar eclipse?",
        "想在夜空中找到猎户座的大星云。",
        "I want a clear view of the next meteor shower.",
        "金星什么时候会出现在日落后的西边？",
        "Which eyepiece will show the craters on the Moon?",
        "城里的光污染让人很难观测银河。",
        "How do I track a comet against the stars?",
        "拍摄土星光环需要多大的天文口径？",
    ),
    (
        "How often should I water the tomato seedlings?",
        "阳台上的番茄苗移栽后叶子发黄。",
        "My vegetable patch needs better drainage.",
        "菜地里刚长出来的嫩芽被蜗牛吃了。",
        "Is it time to prune the vines in the greenhouse?",
        "给黄瓜搭架子时要不要剪掉侧枝？",
        "I need compost for the raised beds this spring.",
        "育苗盘里的种子迟迟没有发芽。",
        "What can I plant beside the beans to deter pests?",
        "后院种的辣椒开花了却不结果。",
    ),
    (
        "How can I improve my free throws on the court?",
        "队友想在比赛前加练三分投篮。",
        "I keep missing layups with my left hand.",
        "篮下抢到进攻篮板后应该立刻出手吗？",
        "Our point guard struggles to break a full-court press.",
        "教练让中锋在罚球线附近给后卫做掩护。",
        "How should we defend a pick and roll?",
        "运球突破时怎样避免走步违例？",
        "I want to dunk without hitting the rim.",
        "第四节还剩两秒，底线发球怎么布置？",
    ),
    (
        "My molar hurts whenever I chew.",
        "牙医说智齿可能需要拔掉。",
        "Should I book an appointment to have this cavity filled?",
        "补完蛀牙之后喝凉水还是疼。",
        "The dentist recommended a root canal.",
        "口腔检查发现牙龈有些发炎。",
        "I'm worried the crown on my back tooth is loose.",
        "做完正畸要戴多久的保持器？",
        "My gums bleed when I floss.",
        "磨牙上那条裂缝能不能用树脂修复？",
    ),
    (
        "Where do I change trains to get downtown?",
        "这趟地铁要在哪一站换乘？",
        "My rail ticket doesn't show a platform number.",
        "高铁晚点了，还赶得上下一班车吗？",
        "Which subway line runs to the museum?",
        "去市中心的列车从几号站台发车？",
        "I need a seat on the overnight sleeper.",
        "火车票可以在自动售票机上改签吗？",
        "Will the local service stop at every station?",
        "进站刷卡后怎么找到正确的车厢？",
    ),
    (
        "Which colors should I mix for a watercolor sunset?",
        "画风景时怎么调出天空的渐变色？",
        "The paint dries before I can blend the shadows.",
        "用油画刀在画布上怎么堆出厚重的笔触？",
        "I'm trying to capture a reflection with a flat brush.",
        "水彩纸湿透了，颜料全都晕在一起。",
        "My portrait needs stronger highlights on the canvas.",
        "调色板上剩下的丙烯颜料怎样保湿？",
        "Should I add another glaze over the landscape?",
        "这幅静物写生的明暗关系还需要调整。",
    ),
)
TABLE = Path(__file__).resolve().parents[2] / 'analysis/results/lagoon_loop.json'


def load() -> dict[str, np.ndarray]:
    """Get unit FP64 keys, without loading the pretrained weights."""
    raw = json.loads(TABLE.read_text(encoding='utf-8'))['keys']
    if set(raw) != {s for group in TEXTS for s in group}:
        raise ValueError('Semantic keys do not match the frozen vocabulary')
    result = {}
    for k, v in raw.items():
        x = np.asarray(v, dtype=np.float64)
        if (
            x.ndim != 1
            or not np.isfinite(x).all()
            or not np.isclose(np.linalg.norm(x), 1.0, atol=1.0e-6)
        ):
            raise ValueError('Invalid topic key')
        result[k] = x
    return result
