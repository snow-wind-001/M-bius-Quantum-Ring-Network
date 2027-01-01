"""Build the E40 offline report. Calculations read locked local result files."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E40-online.md'
FIRST = tuple('inlet40_'+k for k in ('theory','audit','change_audit','live','words','coach',
                                      'reproduce'))
MORE = FIRST + tuple(sorted(p.stem for p in (ROOT/'analysis').glob('inlet40_*.md')
                            if p.stem not in FIRST))


def chart() -> str:
    """Use logged milestone counts. Changing the slider never simulates a policy."""
    entries = [('A', '', [('bank','继承停问'),('solo','重学停问'),('keep','继承原规则'),
                           ('reset','重学原规则'),('cap','最多五条')]),
               ('B','change_', [('prior','固定先验'),('bank','继承'),('weights','重置度量'),('solo','重学')]),
               ('B','refresh_', [('watch','每课补问'),('recent','补问加衰减')])]
    rows = {'A': [], 'B': []}
    for group, prefix, arms in entries:
        source = ROOT/'analysis/results'/f'inlet40_{prefix}score.json'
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
<label>任务 <select id="world"><option value="A">A　模拟偏好</option><option value="B">B 与 D　引擎归属</option></select></label>
<label>阶段 <select id="stage"><option value="all">九课合计</option><option value="early">前三课</option><option value="middle">中三课</option><option value="late">末三课</option></select></label>
<label>判据 <select id="when"><option value="stable">持续过线</option><option value="n80">曾经过线</option></select></label>
</div>
<label for="paid">每门教学反馈至多 <b id="mark"></b> 次</label>
<input id="paid" type="range" min="0" max="16" value="16" step="1">
<div id="numbers" aria-live="polite"></div>
<small>横条为所选阶段全部课程中的达标比例。右侧教学总数是该阶段真实支出，滑块只查询实际轨迹。提前停问后沿用结课成绩。持续过线由结课后回看整条轨迹确定。固定先验共用语义读出，零次指棋局教学。</small>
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


LIMIT = """
<section class="display" id="limit" aria-labelledby="limit-title">
<h3 id="limit-title">上限随课程数如何变化？</h3>
<label for="courses">连续上课 <b id="length"></b> 门</label>
<input id="courses" type="range" value="100" min="1" max="500" step="1">
<div id="limits" aria-live="polite"></div>
<small>每门 16 次决策。B 最多买 61 次，D 每课预留一次，整个序列最多再买 61 次。图中为教师均答复时每门平均开支的数学上界。横条满刻度为 16 次，与实际学习效果无关。</small>
</section>
<script>
(()=>{
 const x=document.getElementById('courses');
 function refresh(){
   let n=Number(x.value);
   document.getElementById('length').textContent=n;
   let html='';
   for(const [title,cap] of [['B 累计询价',61],['D 保留提问',61+n]]){
     const v=Math.min(16,cap/n);
     html+='<div class="metric bound"><span>'+title+'</span><div class="track"><div style="width:'+100*v/16+'%"></div></div><b>≤ '+(Math.ceil(1000*v)/1000).toFixed(3)+'</b></div>'
   }
   document.getElementById('limits').innerHTML=html
 }
 x.oninput=refresh;refresh()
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
</style></head>"""


def main() -> None:
    opts = ['pandoc','-f','markdown+tex_math_single_backslash','-t','html5','--mathml','--no-highlight']
    doc = subprocess.check_output(opts+['-s','--toc','--toc-depth=2','-H',
        'state-readout/style.html',SOURCE.name],cwd=SOURCE.parent,text=True)
    doc = doc.replace('</head>',STYLE+DESIGN)
    for mark,body in [('<!--plot-->',chart()),('<!--limit-->',LIMIT)]:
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
