"""Build the E41 offline report. Calculations read locked local result files."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E41-online.md'
FIRST = tuple('strait41_'+k for k in ('theory','live','tape','repeat','audit','alias_audit',
                                     'return_audit','reproduce'))
MORE = FIRST + tuple(sorted(p.stem for p in (ROOT/'analysis').glob('strait41_*.md')
                            if p.stem not in FIRST))


def chart() -> str:
    """Use logged milestone counts. Changing the slider never simulates a policy."""
    entries = [('B','alias_', [('bank','继承'),('solo','逐课重学'),('five','固定五次'),('prior','均匀解释')]),
               ('D','return_', [('bank','历史混合'),('solo','逐课重学'),('hard','共享截步'),
                                ('open','回访保护'),('fade','简单衰减'),('prior','均匀解释')])]
    rows = {'B': [], 'D': []}
    for group, prefix, arms in entries:
        source = ROOT/'analysis/results'/f'strait41_{prefix}score.json'
        observed = json.loads(source.read_bytes())['observed']
        for arm, label in arms:
            details = observed[arm]
            for item in details.values():
                assert len(item['stable']) == len(item['n80']) == 17
                assert item['stable'][-1] == item['held'] and item['n80'][-1] == item['reached']
            rows[group].append([label, details])
    return """
<section class="display" id="curve" aria-labelledby="curve-title">
<h3 id="curve-title">付了几次费，有多少课过线？</h3>
<div class="controls">
<label>任务 <select id="world"><option value="B">B　固定简称</option><option value="D">D　改名与恢复</option></select></label>
<label>阶段 <select id="stage"><option value="all">九课合计</option><option value="early">前三课</option><option value="middle">中三课</option><option value="late">末三课</option></select></label>
<label>判据 <select id="when"><option value="stable">持续过线</option><option value="n80">曾经过线</option></select></label>
</div>
<label for="paid">每门教学反馈至多 <b id="mark"></b> 次</label>
<input id="paid" type="range" min="0" max="16" value="16" step="1">
<div id="numbers" aria-live="polite"></div>
<small>横条为所选阶段全部课程中的达标比例。右侧教学总数是该阶段真实支出，滑块只查询实际轨迹。提前停问后沿用结课成绩。持续过线由结课后回看整条轨迹确定。均匀解释共用语义读出，零次指棋局教学。</small>
</section>
<script>
(()=>{
 const data=DATA;
 const el=id=>document.getElementById(id);
 function render(){
   const count=Number(el('paid').value);
   el('mark').textContent=count;
   const stage=el('stage').value;
   let html='<div class="metric legend"><span>方案</span><span>达标比例</span><span>过线 / 总数</span><span>教学总数</span></div>';
   for(const [title,all] of data[el('world').value]){
     const r=all[stage],n=r[el('when').value][count];
     html+='<div class="metric"><span>'+title+'</span><div class="track"><div style="width:'+100*n/r.count+'%"></div></div><b>'+n+' / '+r.count+'</b><b>'+r.cost+'</b></div>';
   }
   el('numbers').innerHTML=html;
 }
 for(const key of ['paid','when','world','stage'])el(key).oninput=render;
 render()
})();
</script>""".replace('DATA', json.dumps(rows, ensure_ascii=False, separators=(',',':')))


def benchmark() -> str:
    """Switch tasks without preselecting the easiest time and scope."""
    scores = json.loads((ROOT/'analysis/results/strait41_score.json').read_bytes())['scores']
    values = []
    for name,title in [('prior','原四图先验'),('now','只看现在'),('static','静态棋形'),
                       ('cut','同权去事件'),('full_4101_single','单网单方向'),('full','逐手模型')]:
        v = scores['all'][name]['per_task']
        values.append([title,[scores['change'][name]['accuracy'][0]]+v])
    return """
<section class="display" id="matrix" aria-labelledby="chartTitle">
<h3 id="chartTitle">指定过去时刻，判断能改进多少？</h3>
<label for="scope">任务 </label><select id="scope"><option>全部六项变化</option></select>
<div id="grid" aria-live="polite"></div>
<small>满格为 100%，橙线为 80%。只看现在用同一逐手模型的当前归属替代变化量。静态棋形在所需的两个时刻分别保留棋盘，不额外使用逐手事件。单网单方向取首个初始化、原始朝向。</small>
</section>
<script>
(()=>{
 const rows=DATA;
 const sel=document.getElementById('scope');
 for (const k of ['当前归属','四手变化','八手变化'])
   for(const v of ['本点','十字邻域','斜邻域'])sel.add(new Option(k+' · '+v));
 function render(){
   let html='';
   for(const [title,arr] of rows){
     const p=arr[sel.selectedIndex]*100;
     html+='<div class="metric bound"><span>'+title+'</span><div class="track"><div style="width:'+p+'%"></div></div><b>'+p.toFixed(2)+'%</b></div>'
   }
   document.getElementById('grid').innerHTML=html
 }
 sel.oninput=render;render()
})();
</script>""".replace('DATA',json.dumps(values,ensure_ascii=False))


MIX = """
<section class="display" id="mix" aria-labelledby="guardTitle">
<h3 id="guardTitle">新旧经验冲突时，保留多少更新？</h3>
<label for="ratio">把封存时刻的锚点间隔记为 1，当前共享参数给它的间隔为 <b id="value"></b></label>
<input type="range" id="ratio" min="-2" max="1.5" step=".05" value="-1">
<div id="explain" aria-live="polite"></div>
<small>这是一条锚点的数学演示。对新课可使用全部新参数。只有回到这门旧课时才按下界限制共享比例，其余取自这门课自身的快照。</small>
</section>
<script>
(()=>{
 const r=document.getElementById('ratio');
 function change(){
  let b=Number(r.value),s=b>=.5 ? .5 : .25/(1-b);
  document.getElementById('value').textContent=b.toFixed(2);
  document.getElementById('explain').innerHTML='直接各取一半，旧间隔为 <b>'+((1+b)/2).toFixed(3)+'</b>。允许共享 <b>'+(s*100).toFixed(2)+'%</b> 时，旧间隔为 <b>'+(1+s*(b-1)).toFixed(3)+'</b>。<div class="track"><div style="width:'+s*100+'%"></div></div>'
 }
 r.oninput=change;change()
})();
</script>"""

DESIGN = """
<style>
p,li{overflow-wrap:anywhere}
.display{background:#f0f6f3;border:1px solid #d4e3dc;border-radius:12px;margin:22px 0;padding:18px 24px}
.display h3{margin:0 0 12px}.controls{display:flex;gap:8px 17px;flex-wrap:wrap;margin-bottom:16px}
.display input{display:block;width:100%;margin:8px 0 15px;accent-color:#067662}
.display select{padding:5px 8px;border-radius:5px;color:#154c45;background:white;border:1px solid #a3bbb7;font:inherit}
.display label{font-size:15px;color:#28514c}.display small{display:block;margin-top:14px;line-height:1.6;color:#465b58}
.metric{display:grid;grid-template-columns:6em 1fr 5.4em 4.7em;gap:12px;align-items:center;margin:10px 0;line-height:1.55;font-size:15px;font-variant-numeric:tabular-nums}
.bound{grid-template-columns:6em 1fr 5.4em}.metric b{text-align:right;white-space:nowrap;color:#163e3a}
.metric .track{border-radius:3px;background:#d7e4df}.metric .track div{background:#147663}
.bound:nth-child(2) .track div{background:#4c679c}
.metric.legend{padding:6px 0;border-bottom:1px solid #c6d8d2;color:#526865}
.legend span:nth-child(n+3){text-align:right}
@media(max-width:650px){
.display{padding:12px}.display label{font-size:14px}.metric{font-size:12px;gap:4px;grid-template-columns:5.4em minmax(20px,1fr) 5.2em 4.3em}
.bound{grid-template-columns:6em 1fr 5em}.display small{font-size:13px}
math[display=inline]{max-width:100%;display:inline-block;overflow-x:auto;vertical-align:middle}
}
#matrix .track{position:relative}#matrix .track::after{content:'';position:absolute;top:0;bottom:0;left:80%;border-left:2px solid #da8731}
#matrix .bound:last-child .track div{background:#147663}
#explain{font-size:15px;margin-bottom:12px}#explain .track{margin:10px 0;background:#8496b3}
@media(max-width:650px){#matrix select{max-width:100%}}
</style></head>"""


def main() -> None:
    opts = ['pandoc','-f','markdown+tex_math_single_backslash','-t','html5','--mathml','--no-highlight']
    doc = subprocess.check_output(opts+['-s','--toc','--toc-depth=2','-H',
        'state-readout/style.html',SOURCE.name],cwd=SOURCE.parent,text=True)
    doc = doc.replace('</head>',STYLE+DESIGN)
    for mark,body in [('<!--plot-->',chart()),('<!--maps-->',benchmark()),('<!--guard-->',MIX)]:
        if doc.count(mark)!=1:
            raise ValueError(mark)
        doc = doc.replace(mark,body)
    parts = ['<h2 id="appendices">附录与复验记录</h2><p>点击标题展开。原始记录和程序在工程内。</p>']
    for key in MORE:
        name = key
        md = (ROOT/'analysis'/f'{name}.md').read_text()
        md = md.replace(r'\pmod {17}', r'\;(\mathrm{mod}\,17)')
        md = re.sub(r'\{\\rm\s+([a-zA-Z]+)\}', r'{\\mathrm{\1}}', md)
        title = escape(md.splitlines()[0].lstrip('# '))
        part = subprocess.check_output(opts+['--id-prefix',name+'-'],input=md,text=True)
        part = re.sub(r'href="(?!https?:|#|mailto:|/)([^"]+)"',
                      lambda m:'href="../analysis/'+m[1]+'"',part)
        parts.append(f'<details id="{name}"><summary>{title}</summary>{part}</details>')
    doc = doc.replace('</body>','\n'.join(parts)+'''
<script>
function follow(){
 const el=document.getElementById(decodeURIComponent(location.hash.slice(1)))
 if(el && el.tagName==="DETAILS"){el.open=true;el.scrollIntoView()}
}
addEventListener("hashchange",follow)
follow()
</script></body>''')
    for key in MORE:
        name = key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()
