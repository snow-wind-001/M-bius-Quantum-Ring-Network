"""Render the Go15 report and machine-readable aggregate from verified per-seed receipts."""
import itertools
import json
import math
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"analysis/results"
SEEDS=(1009,1013,1019,1021,1031)
DEPTHS=(1,2,4,8)


def load(name):
    return [json.loads((OUT/f"go15_{name}_{s}.json").read_text()) for s in SEEDS]


def pc(value):
    return f"{100*value:.2f}%"


def boot(values):
    samples=sorted(st.mean(x) for x in itertools.product(values,repeat=len(values)))
    return [st.mean(values),samples[round(.025*(len(samples)-1))],samples[round(.975*(len(samples)-1))]]


def row(items):
    return "| "+" | ".join(str(x) for x in items)+" |"


def table(head,items):
    return "\n".join([row(head),row(["---"]*len(head)),*[row(x) for x in items]])


def run():
    audit=json.loads((OUT/"go15_audit.json").read_text())
    assert audit["verified"]
    online,replay,diverse=load("online"),load("rehearsal"),load("diverse")
    tactical,control,games=load("tactical"),load("controls"),load("games")
    memory,native=load("memory"),load("native_memory")
    summary={"audit":audit,"online":{},"depth":{},"challenge":{},"games":{},"memory":{}}
    pages=["# Go15 · 小模型怎样在继续学习时保留旧判断","五个种子 · 10×10 围棋 · 2026-11-28"]
    pages+=["五种子沿用已有围棋先验与劫／自杀规则题，保护对比使用共同掌握的锚点。局内计算另用新生成的追吃题，记忆压缩用延迟落子查询。以下分别回答三个问题。"]
    pages+=["## 哪种旧样本值得保存",
      "A 阶段有 2,048 条、B 阶段有 1,024 条真实反馈，先预测后更新，每 16 条新反馈有一次更新机会。三个模型共用八对训练锚点，要求三者都答对且正确分差大于 0.02。三个模型各以自身初始分差的一半为下界，按当前参数重算并复核真实更新。交错训练从相同棋盘先验开始，保留两条流各自的次序，按 A、B、A 重排同一批样本，192 次更新。A、B 各有 256 条留出题／种子。交错实验检验能否共存。"]
    names={"spatial":"位置正交环","identity":"衰减恒等","previous":"上一观察寄存器"}
    variants=("free","adaptive","interleaved","anchor_free","anchor_adaptive","diverse_free","diverse_adaptive")
    labels=("顺序无保护","顺序余量保护","交错","原锚点复习","原锚点复习＋保护","均匀复习","均匀复习＋保护")
    tab=[];small=[];cost=[]
    for layout in names:
        infos=[x["layouts"][layout] for x in online]
        small.append([names[layout]]+[pc(st.mean(next(c["a"]["accuracy"] for c in v["a_curve"] if c["feedback"]==n) for v in infos)) for n in (32,128,512,1024,2048)])
        for key,label in zip(variants,labels):
            if "_" in key:
                pool,mode=key.split("_")
                rs=[v["methods"][layout+"_"+mode] for v in (replay if pool=="anchor" else diverse)]
            else:
                rs=[v["variants"][key] for v in infos]
            a=[v["after"]["a"]["accuracy"] for v in rs]
            b=[v["after"]["b"]["accuracy"] for v in rs]
            drop=[v["before_b"]["a"]["accuracy"]-y for v,y in zip(infos,a)]
            gain=[y-v["before_b"]["b"]["accuracy"] for v,y in zip(infos,b)]
            gate=st.mean(a)>=.8 and st.mean(drop)<=.05 and st.mean(b)>=.9 and st.mean(gain)>=.10
            passed=sum(x>=.8 and d<=.05 and y>=.9 and g>=.1 for x,d,y,g in zip(a,drop,b,gain))
            steps=[w for v in rs for w in v["steps"]]
            record={"a":a,"b":b,"mean_drop":st.mean(drop),"accepted":sum(w['accepted'] for w in steps),
                "attempts":len(steps),"mean_norm":st.mean(w["step_norm"] for w in steps),
                "joint":gate if key!="interleaved" else None,"joint_seeds":passed if key!="interleaved" else None,
                "seconds":sum(v["seconds"] for v in rs)}
            summary["online"][layout+"_"+key]=record
            tab.append([names[layout],label,pc(st.mean(a)),pc(st.mean(b)),"参照" if key=="interleaved" else f"{'通过' if gate else '未过'}（{passed}/5）"])
            extra=0 if "_" not in key else (32256 if key.startswith("diverse") else rs[0]["replay_tensor_bytes"])
            hard=infos[0]["variants"]["adaptive"]["constraint_bytes"] if key.endswith("adaptive") else 0
            # The implementation clones anchor features for hard checks; the replay source remains separate.
            cost.append([names[layout],label,15360 if key=="interleaved" else 5120,1280 if "_" in key else 0,f"{record['accepted']}/{len(steps)}",f"{record['mean_norm']:.4f}",hard,extra,round(record["seconds"])])
    pages+=[table(["记忆","学习安排","旧 A","新 B","均值门槛（达标种子）"],tab),
       "预设联合门槛要求旧 A≥80%、下降≤5 个百分点，以及新 B≥90%、提升≥10 个百分点。均值与个别训练种子分别计分。固定复习与均匀复习是探索性补测，统一每窗加 4 条旧样本，共 256 次／种子。均匀方案采用成对 reservoir sampling，从 1,024 对旧训练样本中保留 128 对。三张二值棋盘平面按位打包，元数据保持 float32，查询与标签各用 1 字节；张量合计 32,256 字节。旧样本没有新增外部标签。训练期还需随机数状态和计数器。"]
    violations=sum(r["methods"]["spatial_free"]["violations"] for r in diverse)
    pages.append(f"同样使用均匀复习时，正交模型在 80 个已保存的 margin 下界中，无硬保护有 {violations} 个最终未达标，有硬保护为 0。分差下界违规未必已经导致分类翻转。")
    deltas={}
    for layout in names:
        x=summary["online"][layout+"_diverse_adaptive"];y=summary["online"][layout+"_adaptive"]
        z=summary["online"][layout+"_diverse_free"]
        for key,base in (("against_guard",y),("against_diverse_free",z)):
            deltas[layout+"_"+key]={f:boot([100*(i-j) for i,j in zip(x[f],base[f])]) for f in ("a","b")}
    summary["paired_replay_differences_pp"]=deltas
    pages+=["配对差以五个训练种子为单位，穷举 3,125 个重采样，仅作描述。下表是均匀复习＋保护减去指定对照，单位为百分点。",table(["结构","对照","旧 A 差 [95%]","新 B 差 [95%]"],[[names[k],lab]+[f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for v in deltas[k+"_"+kind].values()] for k in names for kind,lab in (("against_guard","相同保护、无复习"),("against_diverse_free","相同复习、无保护"))]),
        "### 少量反馈与更新代价",table(["结构","32","128","512","1,024","2,048"],small),
        "下表的反馈和实际用时是五种子合计，顺序方案只统计 B 阶段。更新范数包含被拒绝的零步，用时含末次评估及主矩阵的中途评估，进程并行且负载不同。字节为每种子约束／复习张量，不含优化器、主模型与工作区。原锚点复习＋保护在脚本中保留了复习源和保护器副本，表中分列。各模型的 Adam 张量字节与逐窗范数在原始在线 JSON 中。",table(["结构","安排","新反馈","旧训练读取","接受/尝试","平均步长","保护 B","复习 B","秒"],cost)]
    fresh=load("holdout")
    fresh_rows=[]
    summary["fresh"]={}
    for v in ("free","adaptive"):
        ds=[z["before"]["a"]["accuracy"]-z["after"][v]["fresh"]["a"]["accuracy"] for z in fresh]
        aa=[z["after"][v]["fresh"]["a"]["accuracy"] for z in fresh]
        bb=[z["after"][v]["fresh"]["b"]["accuracy"] for z in fresh]
        gains=[b-z["before"]["b"]["accuracy"] for b,z in zip(bb,fresh)]
        seed_pass=sum(a>=.8 and b>=.9 and d<=.05 and g>=.10 for a,b,d,g in zip(aa,bb,ds,gains))
        passed=st.mean(aa)>=.8 and st.mean(bb)>=.9 and st.mean(ds)<=.05 and st.mean(gains)>=.10
        summary["fresh"][v]={"a":aa,"b":bb,"drop":ds,"gain":gains,"joint":passed,"seed_pass":seed_pass}
        fresh_rows.append([v,pc(st.mean(aa)),pc(st.mean(bb)),f"{100*st.mean(ds):.2f}","通过" if passed else "未过",f"{seed_pass}/5"])
    pages+=["### 锁定均匀复习后的新局面复核","另生成 5,120 条规则题，逐对排除与原训练、原留出或本次其他对的终盘／执色／查询重复。训练种子不变。再次运行主正交模型后，原留出得分与原记录完全相同，再读新题。",table(["均匀复习方案","新留出旧 A","新留出新 B","旧下降 / 百分点","均值联合门槛","达标种子"],fresh_rows)]
    pages+=["## 多想几轮，哪些动作得到纠正",
      "每手仅向已学会 A 的冻结正交环写入一次。临时工作状态从零起步，可反复读取同一棋盘、目标标记与位置查询内容。用 2,048 道独立训练题、128 次参数更新训练战术头，每个深度 1、2、4、8 的损失等权，随后固定参数与输入。每种子留出 320 道。局部追逃规则限定进攻填气，防守可长气、提邻近打吃棋串或停着，三气判逃；最多搜九手，仅保留两个候选均合法且一胜一逃的棋形。标签表示这个局部博弈的结果。模型测试时外部搜索为零。"]
    depth_table=[]
    for model in ("shared","untied","attention","transformer"):
        rows=[c["results"]["transformer_ordinary"] for c in control] if model=="transformer" else [c["models"][model]["depths"] for c in tactical]
        params=control[0]["parameters"] if model=="transformer" else tactical[0]["models"][model]["parameters"]
        for depth in DEPTHS:
            ds=[r[str(depth)] for r in rows]
            rec={"n":1600,"correct":sum(v["correct"] for v in ds),"wr":sum(v["wrong_to_right"] for v in ds),
                 "rw":sum(v["right_to_wrong"] for v in ds),"ms":1e3*sum(v["seconds"] for v in ds)/1600}
            summary["depth"][f"{model}_{depth}"]=rec
            depth_table.append([model,params,depth,pc(rec["correct"]/1600),rec["wr"],rec["rw"],f'{rec["ms"]:.3f}'])
    pages +=[table(["工作块","头参数","K","留出正确率","错→对","对→错","毫秒/题"],depth_table),
      "shared 为局部共享卷积，untied 为同宽独立卷积层，在相同 K 下执行相同的算子次数。attention 在卷积上增加共享注意力，transformer 为标准共享的预归一化自注意力＋前馈层，带固定二维位置编码。各模型参数、速度与有效容量不同。时间使用 CPU、批量 16，仅统计工作头，不含写历史。"]
    by_depth=[]
    for bounds in ((1,4),(5,6),(7,9)):
        rr=[]
        for k in DEPTHS:
            scores=[p["label"]==a for v in tactical for p,a in zip(v["test"],v["models"]["shared"]["depths"][str(k)]["choices"]) if bounds[0]<=p["depth"]<=bounds[1]]
            rr.append(pc(st.mean(scores)))
        by_depth.append([f"{bounds[0]}–{bounds[1]}",len(scores),*rr])
    pages+=[table(["规则验证所需手数","题数","K1","K2","K4","K8"],by_depth)]
    challenges=[]
    for model in ("shared","transformer"):
        count=sum(len(c["challenge"]) for c in control)
        for k in DEPTHS:
            rows=[c["results"][model+"_challenge"][str(k)] for c in control]
            both=sum(r["pairs_both"] for r in rows)
            correct=sum(r["correct"] for r in rows)
            summary["challenge"][f"{model}_{k}"]={"pairs":count//2,"both":both,"correct":correct}
            challenges.append([model,k,pc(correct/count),f"{both}/{count//2}",sum(r["wrong_to_right"] for r in rows),sum(r["right_to_wrong"] for r in rows)])
    pages+=["普通题的一步得分较高，故另作事后配对诊断。保持目标点曼哈顿半径二内棋形、执色和两个候选相同，改变远处棋子，独立验证正确动作翻转。生成器每根最多尝试 80 次，实际五种子各得到 "+str([len(c["challenge"])//2 for c in control])+" 对。这些是经过筛选的困难反例，不代表整盘棋的自然发生率。",table(["工作块","K","逐题正确率","成对全对","错→对","对→错"],challenges)]
    reset=sum(c["models"]["shared"]["reset_correct"] for c in tactical)
    pages += [f"冻结共享头在 K8 清空前一观察后答对 {reset}/1600 道，原条件为 {summary['depth']['shared_8']['correct']}/1600。战术任务告知目标棋串，多步计算的收益不能自动归因于先前观察。"]
    game_rows=[]
    for k in (1,8):
        gs=[g for r in games for g in r["games"] if g["depth"]==k]
        dif=sum(d[-1]!=d[-2] for g in gs for d in g["queries"])
        item={"wins":sum(g["win"] for g in gs),"games":len(gs),"queries":sum(len(g["queries"]) for g in gs),
              "changed_fallback":dif,"margin":st.mean(g["margin"] for g in gs)}
        summary["games"][k]=item
        game_rows.append([k,f"{item['wins']}/{len(gs)}",f"{item['margin']:.2f}",item["queries"],dif])
    flips=[(a,b) for r in games for a,b in zip(r["games"][::2],r["games"][1::2])]
    game_ci=boot([100*st.mean(b["win"]-a["win"] for a,b in zip(r["games"][::2],r["games"][1::2])) for r in games])
    summary["games_paired_difference_pp"]=game_ci
    pages+=["### 完整 10×10 棋局",table(["K","胜局","平均目差","追击选择次数","改变后备着法"],game_rows),
       f"每种子 12 个开局、双方换色，使用两个启发式对手，来自 4／24／60 手开局。止于连续两次停着。工作头在符合条件的局面给出战术动作，其余落子使用同一后备策略。参数在比赛中冻结。120 对同开局同执色的比较中，{sum(a['moves']!=b['moves'] for a,b in flips)} 对轨迹不同，{sum(a['win']!=b['win'] for a,b in flips)} 对胜负不同。K8 减 K1 的胜率差为 {game_ci[0]:+.2f} 个百分点，五种子配对描述区间 [{game_ci[1]:+.2f}, {game_ci[2]:+.2f}]。"]
    pages+=["## 同样的历史查询要花多少字节",
       "每种子重放已有 Go14 完整比赛，前 16 局拟合低容量线性读出，后 8 局留出，同开局的换色对绝不跨集合。查询四、八或十六手前的真实落子，备选为同棋局近十八手中的另一同色落子。跑过开头十八手后每四手出题，排除停着与相同候选。以正确位置打分高于干扰位置计对，平分计半。结果仅衡量延迟动作检索。专用 FIFO 可以直接保存动作编号。"]
    mem=[]
    def add(name,budget,probe,values):
        summary["memory"][name]={"state_bytes":budget,"probe_bytes":probe,"accuracy":values}
        mem.append([name,budget,probe,*map(pc,values)])
    for key in ("fifo_5","fifo_9","fifo_17","identity_32_int8","orth_32_int8","similar_32_int8","orth_128_fp32"):
        rows=[[v for v in s["rows"] if v["kind"]==key] for s in memory]
        add(key,rows[0][0]["state_bytes"],rows[0][0]["probe_bytes"],[st.mean(next(v["accuracy"] for v in x if v["delay"]==d) for x in rows) for d in (4,8,16)])
    for slots in (10,25,100):
        for rings in (2,6):
            for bits in (8,32):
                rows=[[v for v in s["rows"] if (v["slots"],v["rings"],v["bits"])==(slots,rings,bits)] for s in native]
                add(f"原环 {slots} 槽/{rings} 环/{bits} bit",rows[0][0]["state_bytes"],rows[0][0]["probe_bytes"],[st.mean(next(v["accuracy"] for v in x if v["delay"]==d) for x in rows) for d in (4,8,16)])
    pages +=[table(["形式","持久状态 B","每延迟读出 B","4 手","8 手","16 手"],mem),
       "原环使用真实 A 检查点。位置 p 映射到 p mod 槽数，同槽写入取平均；保留最慢的两环或全部六环，每环保留完整 16 维旋转。int8 每环每流额外计一个 float32 尺度，算法中间计算用 float32。原形状复算与既有核心逐步逐元素核对。简化的随机特征环直接编码公开落子编号，用相同衰减和普通、正交或稳定相似传播，int8 使用固定尺度。简化环与原环使用不同输入表示和读出特征，横跨两组比较是系统成本比较。FIFO 计入游标和有效长度。字节列不包括共享固定权重、代码表与临时工作空间；三种延迟各有自己的线性读出，表列每个读出的大小。此处离线拟合读出，不使用在线优化器或行为锚点。"]
    pages+=["## 如何复核",f"已重放 {audit['complete_games']} 局，独立递归裁判核验 {audit['ordinary_verified']} 道普通留出题和 {audit['counterfactual_pairs']} 对答案相反的棋形。主实验和补测共 {audit['protected_runs']} 个受保护运行。有限锚点的边界比较与原实现一致，使用 float32 的 floor−1e−5。相同窗口上的浮点精度属于协议。", "[主协议](go15_plan.md) · [补测动机与协议](go15_supplement.md) · [审计结果](results/go15_audit.json) · [完整汇总](results/go15_summary.json) · [实现与运行入口](../experiments/go15_online.py)。"]
    pages.append("战术题的深度曾少算一次无合法进攻着的裁判检查。修正后重新训练和对局：26 道普通题、5 个难例分支的最小验证深度各增一层。逐项比较确认所有标签、各头留出选择和 240 局棋谱一致。独立裁判同时检查每题再少一层时不能判定两候选。[更正回执](results/go15_depth_correction.json)。")
    pages+=["## 实验结论与使用边界",
      "在既有棋盘先验和当前规则流上，优先保存不同旧棋形的成对样本，每 16 条新反馈复习 4 条。需要兑现已保存行为分差下界时使用当前参数保护，同时核算约束法向量的内存与重算耗时。固定锚点或单独增加查询次数仍难覆盖未见棋形。",
      "局内共享工作状态已经能在不重复写入历史的条件下运行。K8 在普通题既纠错也引入新错，在反转难例仅有 28/123 对两边都正确；本轮没有选出可泛化的自适应停机规则。更长上下文或更多环数应留给需要这些条件的任务。",
      "对于已知的固定延迟落子查询，可用动作编号缓存作为工程基线。对于未知任务的通用历史表示，原环 int8 测得了内存与正确率的折中；选择量化或减少槽数时应依任务误差预算取舍。这一项没有验证在线联合保持或整盘收益。"]
    for s in SEEDS:
        pages.append(str(s)+"　"+" · ".join(f"[{label}](results/go15_{name}_{s}.json)" for name,label in (("online","主对照"),("rehearsal","原锚点复习"),("diverse","均匀复习"),("holdout","新题复核"),("tactical","追吃"),("controls","难例"),("games","完整棋谱"),("memory","延迟查询"),("native_memory","原环压缩"))))
    best=summary["online"]["spatial_diverse_adaptive"]
    bare=summary["online"]["spatial_diverse_free"]
    pages.insert(3,f"**本轮判断。** 位置正交环在交错学习下可同时掌握 A 和 B。先学 A 再学 B 时，单用真实行为保护留下 {pc(st.mean(summary['online']['spatial_adaptive']['a']))} 的旧判断。成对均匀复习＋保护得到旧 {pc(st.mean(best['a']))}、新 {pc(st.mean(best['b']))}，均匀复习单独得到旧 {pc(st.mean(bare['a']))}、新 {pc(st.mean(bare['b']))}。两项机制需分别归因。局部工作状态可用于额外计算，八步在普通题和整盘对局中的收益随样本而变。")
    (OUT/"go15_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    md=ROOT/"analysis/go15_report.md"
    md.write_text("\n\n".join(pages)+"\n")
    html=subprocess.check_output(["pandoc",str(md),"--standalone","--metadata","title=Go15 · 围棋在线学习、循环推理与存储成本","--toc","--toc-depth=2","--mathml"],text=True)
    css="<style>html{background:#f8f7f1;color:#23362c}body{max-width:66rem;margin:auto;padding:2rem clamp(1rem,4vw,4rem);font:16px/1.75 system-ui,sans-serif}h1,h2,h3{color:#164f3e}h2{margin-top:3rem;border-bottom:1px solid #9db1a6}table{display:block;overflow-x:auto;border-collapse:collapse;max-width:100%}td,th{padding:.32rem .64rem;border-bottom:1px solid #ced8d0;white-space:nowrap}a{color:#07583f}nav li{margin:.25rem 0}header{display:none}</style>"
    html=html[:html.index("<style>")]+css+html[html.index("</style>")+8:]
    (ROOT/"analysis/go15_report.html").write_text(html)


if __name__=="__main__":
    run()
