"""E25. Independent bilingual messages and the unchanged E24 semantic key format."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

TEXTS = (
    (
        "The buns split along the sides instead of opening at the score.",
        "冷藏一夜的老面早上还要回温多久？",
        "A wet towel over the proofing bowl kept the surface from forming a skin.",
        "我试着把面筋揉到能拉出透明薄膜。",
        "Nothing sticks to the banneton since I started dusting it with rice flour.",
        "刚出炉就切片，里面都粘在锯齿刀上了。",
        "Would a longer second rise give these dinner rolls a lighter texture?",
        "盐放早了会影响酵母在面团里起作用吗？",
    ),
    (
        "The frog end feels heavy when I draw a long downstroke.",
        "换把时总有一个音偏低，慢练也没找到原因。",
        "Could the first desk mark where we change bow direction in bar twelve?",
        "那根空弦一拉响，旁边几根也跟着振动。",
        "I can't keep both notes in tune during the double stops.",
        "乐谱上标的跳弓到了快板就不好控制了。",
        "We agreed to pluck the whole passage instead of using the bow.",
        "肩托垫高一点以后，下巴不用一直夹紧琴身了。",
    ),
    (
        "Will a narrow filter make the nebula stand out against the city glow?",
        "想查一下明早月亮遮住恒星的具体时刻。",
        "The long exposure turned every star into a tiny arc.",
        "赤道仪没对准北极星，目标很快就飘出视野了。",
        "Those four bright dots beside Jupiter changed places overnight.",
        "能不能用双筒镜分辨昴星团里的几颗亮星？",
        "What time does the Milky Way clear the ridge tonight?",
        "昨天守到半夜，只看到两道流星划过。",
    ),
    (
        "The first true leaves are out, so I'm thinning the radishes today.",
        "移栽前先让小苗每天在室外待一会儿。",
        "Aphids have taken over the undersides of my pepper leaves.",
        "南瓜只开雄花，迟迟不见小瓜长出来。",
        "Should I mound more soil around the potato stems?",
        "露台花盆里的生菜抽薹了，还值得留着吗？",
        "We laid straw between the rows to keep the weeds down.",
        "前茬收完豌豆，这块地接着种什么好？",
    ),
    (
        "Our center picked up a fifth foul going for the rebound.",
        "边线球发出来以后，底角那个人完全空了。",
        "Can a defender stay in the lane that long without guarding anyone?",
        "对方打联防时，外围倒球总找不到投篮机会。",
        "The referee counted the shot even though the buzzer went off midair.",
        "快攻二打一，是分给队友还是自己上篮？",
        "Their rookie made both attempts from the stripe.",
        "左手胯下运球一加速就容易碰到膝盖。",
    ),
    (
        "Cold air stings where a filling fell out yesterday.",
        "戴上新的牙套后，后槽牙咬不到一起。",
        "Could the hygienist remove the buildup behind my lower incisors?",
        "医生取了咬合印模，说下周来试戴临时牙冠。",
        "The wire on my braces is scraping the inside of my cheek.",
        "乳牙还没松，恒牙已经在后面长出来了。",
        "I keep waking up with a sore jaw from grinding at night.",
        "拔完智齿留下的小洞总塞东西。",
    ),
    (
        "They've coupled two sets together and my carriage is at the far end.",
        "闸机显示没有出站记录，换乘通道里能补票吗？",
        "The express runs straight through our stop after rush hour.",
        "站内广播说开往北边的列车临时改到对面月台。",
        "My reservation says upper berth, but I asked for a lower one.",
        "错过了末班地铁，出口也快关了。",
        "Is the weekend engineering work replacing our usual service with buses?",
        "电子票上写着二等座，我怎么找对应的候车区？",
    ),
    (
        "A pinhead of burnt sienna warmed up the skin tones.",
        "远处那排树我想用干笔轻轻扫出来。",
        "My wash dried with a dark tide mark around the edge.",
        "先在底稿上铺一层薄薄的灰色，再一点点提亮。",
        "Do I wait until the oils are completely dry before applying varnish?",
        "调出来的绿色太脏，和旁边的橙色一混就发灰。",
        "I left the white of the paper showing through for the glint on the glass.",
        "画架上的布好像有点松，落笔时总往里陷。",
    ),
    (
        "The new zipper puckers all the way down the back of my dress.",
        "裤脚想放长两厘米，原来的折痕还能熨掉吗？",
        "I've pinned the sleeves in but the cuffs hang at different heights.",
        "领口的包边条要斜着裁才贴得平。",
        "A broken needle left a hole in the lining of my jacket.",
        "这条裙子腰太松，能不能从两边各收一道省？",
        "The bobbin thread keeps bunching up under the fabric.",
        "衬衫门襟的扣眼开得太大，穿上总自己松开。",
    ),
    (
        "Halfway down the reef my mask started filling with water.",
        "沉船旁边有点暗，潜伴的手势我没看清。",
        "I could hear bubbles escaping from the spare regulator.",
        "配重带减了两块铅以后，水下悬停轻松多了。",
        "We logged the depth and bottom time back on the boat.",
        "气瓶的压力表在海底读起来不太方便。",
        "The instructor checked our fins and buoyancy vests before we went overboard.",
        "升到五米做停留时，头顶全是小气泡。",
    ),
    (
        "Which bin takes a pizza box with grease soaked into the lid?",
        "旧电池能不能和坏掉的节能灯放在同一个回收点？",
        "The collection crew left our blue cart because it had food scraps in it.",
        "小区门口多了个专收废旧衣物的箱子。",
        "Should the metal lid come off before this jar goes in the curbside crate?",
        "喝完的纸盒压扁以后，是投蓝桶还是灰桶？",
        "Saturday is the only day they'll accept bulky furniture at the drop-off site.",
        "果皮和塑料袋混在一起，清运的人让我们先分开。",
    ),
    (
        "She rushes the front door every time I unclip her leash.",
        "小家伙在家会坐下，到了公园一叫就跑远了。",
        "I reward a loose lead with a treat every few steps.",
        "门铃一响它就叫个不停，安静下来才给零食有用吗？",
        "Our puppy finally brings the ball back instead of burying it.",
        "第一次戴胸背带，它只顾着咬带子不肯往前走。",
        "He follows the hand signal for stay until another dog walks past.",
        "想让它听到口令就回笼子，不用每次都拿肉干哄。",
    ),
    (
        "The glaze ran down the cup and stuck it to the kiln shelf.",
        "拉坯时泥团老是偏心，转得越快晃得越厉害。",
        "I attached the mug handle with slip while the body was leather hard.",
        "素烧以后碗底裂开了一条细缝。",
        "The wheel left a spiral across the inside of the bowl.",
        "这批釉料烧出来的颜色比试片深了很多。",
        "Do the plates need more time on the drying rack before firing?",
        "修坯的时候圈足削得太薄，装水后底下会渗。",
    ),
    (
        "The latest radar loop shows a line of storms heading inland.",
        "冷锋过境以后，明早的最低温度会降多少？",
        "Is the fog likely to lift before the morning commute?",
        "手机上说降水概率六成，下午的户外活动还办吗？",
        "Pressure has been falling steadily since noon and the wind is picking up.",
        "这团积雨云会不会在城区上空发展成冰雹？",
        "Both forecast models now put the first snow on Thursday.",
        "沿海地区今晚发布了大风和暴雨预警。",
    ),
    (
        "Can I renew all three books online before the due date?",
        "预约的那本书到了，服务台会替我保留几天？",
        "The catalogue says it's on the shelf, but I can't find that call number.",
        "自助还书机吞了两本，账户里却只消掉一本。",
        "I put a hold on the paperback at the branch across town.",
        "阅览室里的期刊合订本允许外借吗？",
        "My old borrowing card expired while I was away at college.",
        "想请馆员帮忙从外地调一本绝版的工具书。",
    ),
    (
        "A puddle of coolant appeared under the engine after I parked.",
        "踩刹车时方向盘发抖，师傅让我查一下制动盘。",
        "The oil warning light stays on for a few seconds after ignition.",
        "换完火花塞以后，怠速还是忽高忽低。",
        "I hear a clunk from the front suspension whenever I cross a speed bump.",
        "保养单上写着下次要更换变速箱油。",
        "The mechanic found uneven wear on the inside of both front tires.",
        "早上拧钥匙只听见起动机咔咔响，发动机没转起来。",
    ),
)
TABLE = Path(__file__).resolve().parents[2] / 'analysis/results/shoal_loop.json'


def signature() -> str:
    """Digest the exact ordered corpus, independent of source formatting."""
    return sha256(json.dumps(TEXTS, ensure_ascii=False).encode('utf-8')).hexdigest()


def load() -> dict[str, np.ndarray]:
    """Load 128 E24-compatible unit vectors with no LM inference."""
    data = json.loads(TABLE.read_text(encoding='utf-8'))
    if data['corpus'] != signature() or set(data['keys']) != {s for group in TEXTS for s in group}:
        raise ValueError('E25 keys do not match the frozen text set')
    keys = {k: np.asarray(v, dtype=np.float64) for k, v in data['keys'].items()}
    if not all(
        x.shape == (1024,)
        and np.isfinite(x).all()
        and np.isclose(np.linalg.norm(x), 1.0, rtol=0, atol=1.0e-7)
        for x in keys.values()
    ):
        raise ValueError('Invalid E25 key')
    return keys
