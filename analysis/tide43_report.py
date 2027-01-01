"""Build the E43 offline report. Calculations read locked local result files."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E43-online.md'
FIRST = tuple('tide43_'+k for k in ('live','audit','retention','switch_audit','short_audit',
                                     'error','panel_audit','reproduce'))
MORE = FIRST + tuple(sorted(p.stem for p in (ROOT/'analysis').glob('tide43_*.md')
                            if p.stem not in FIRST))


def result(name: str) -> dict:
    """Read the recorded data. Interactive controls only select existing entries."""
    return json.loads((ROOT/f'analysis/results/tide43_{name}.json').read_bytes())


def chart() -> str:
    budget = result('retention')['common_budget']
    data = [[title,budget[k]] for k,title in [('bank','最近继承'),('solo','逐课重学'),('vote','按名计数')]]
    return """
<section class="display" id="curve" aria-labelledby="curveTitle">
<h3 id="curveTitle">每人能负担多少反馈？</h3>
<label for="paid">每人上限 <b id="ceiling"></b> 条，含每三课另付的八条回访</label>
<input type="range" id="paid" min="0" max="96" step="1" value="40">
<div id="numbers" aria-live="polite"></div>
<small>按每人已经走完且付得起的最长课程前缀截取。守住要求封课及此后截至该预算的每次复测均得分至少 80%。满额共 18 人 × 9 门。未结课的进度不折算。</small>
</section>
<script>
(()=>{
 const rows=DATA, r=document.getElementById('paid');
 function change(){
   document.getElementById('ceiling').textContent=r.value;
   let html='<div class="metric legend"><span>方案</span><span>守住</span><span>守住 / 总数</span><span>已完课</span></div>';
   for(const [title,q] of rows){
     const n=q.retained[r.value];
     html+='<div class="metric"><span>'+title+'</span><div class="track"><div style="width:'+100*n/162+'%"></div></div><b>'+n+' / 162</b><b>'+q.finished[r.value]+'</b></div>';
   }
   document.getElementById('numbers').innerHTML=html
 }
 r.oninput=change;change()
})();
</script>""".replace('DATA',json.dumps(data,ensure_ascii=False))


def benchmark() -> str:
    """Side by side comparisons with a single payment convention for each stage."""
    short = result('short')
    switch = result('switch')
    data = {}
    for world in ('stable','shift'):
        rows = []
        for source,key,title in [(switch,'solo','重学'),(switch,'latest','最近继承'),
            (switch,'vote','按名计数'),(switch,'fixed','来源等权'),(switch,'no_old','去早期档'),
            (switch,'bank','三来源'),(short,'solo','短程重学'),(short,'bank','短程三路')]:
            records = source[world]['observed']
            if key in records:
                rows.append([title,{stage:[v['held'],v['cost'],v['count']] for stage,v in records[key].items()}])
        data[world]=rows
    return """
<section class="display" id="matrix" aria-labelledby="matrixTitle">
<h3 id="matrixTitle">教学成本换来了多少门通过？</h3>
<div class="controls">
<label>简称 <select id="world"><option value="stable">保持原意</option><option value="shift">改义再恢复</option></select></label>
<label>阶段 <select id="stage"><option value="all">全程</option><option value="early">前 3 课</option><option value="middle">中 3 课</option><option value="late">末 3 课</option></select></label>
</div>
<div id="grid" aria-live="polite"></div>
<small>通过按当课结课独立卷至少 80% 计。教学数为 18 人实付之和，每阶段另有 144 条回访。短程每课问 2 至 4 次，其他方案至多问 8 次。各环境只列出实际验证过的方案。</small>
</section>
<script>
(()=>{
 const world=document.getElementById('world'), stage=document.getElementById('stage'), rows=DATA;
 function change(){
   let html='<div class="metric legend"><span>方案</span><span>通过</span><span>通过 / 总数</span><span>教学数</span></div>';
   for(const [title,entries] of rows[world.value]){
     const [n,fee,total]=entries[stage.value];
     html+='<div class="metric"><span>'+title+'</span><div class="track"><div style="width:'+100*n/total+'%"></div></div><b>'+n+' / '+total+'</b><b>'+fee+'</b></div>';
   }
   document.getElementById('grid').innerHTML=html
 }
 world.onchange=stage.onchange=change;change()
})();
</script>""".replace('DATA',json.dumps(data,ensure_ascii=False))


def sensitivity() -> str:
    """Count lessons at fixed post hoc thresholds. Never change the training rule."""
    sweep = result('stream')['sweep']
    data = [[t,sweep[k]] for k,t in [('bank','最近继承'),('solo','逐课重学'),('vote','按名计数'),
                                    ('counter','同题计数')]]
    return """
<section class="display" id="mix" aria-labelledby="guardTitle">
<h3 id="guardTitle">通过线提高一点，结论还成立吗？</h3>
<label for="threshold">当前通过线 <b id="value"></b></label>
<input type="range" id="threshold" min="75" max="85" step="1" value="80">
<div id="explain" aria-live="polite"></div>
<small>同题计数在最近继承所买的题上重放。固定 E43A 的课程与全部支付，只重新计数。持续达标用时以反馈次数计，失败仍记 17。正式验收线固定为 80%。</small>
</section>
<script>
(()=>{
 const rows=DATA, r=document.getElementById('threshold');
 function change(){
   document.getElementById('value').textContent=r.value+'%';
   let html='<div class="metric legend"><span>方案</span><span>过线比例</span><span>过线 / 总数</span><span>达标用时</span></div>';
   for(const [title,details] of rows){
     const q=details[r.value];
     html+='<div class="metric"><span>'+title+'</span><div class="track"><div style="width:'+100*q.passed/162+'%"></div></div><b>'+q.passed+' / 162</b><b>'+q.stable.toFixed(2)+'</b></div>';
   }
   document.getElementById('explain').innerHTML=html
 }
 r.oninput=change;change()
})();
</script>""".replace('DATA',json.dumps(data,ensure_ascii=False))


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
.metric .track,.metric .track div{height:10px;border-radius:4px}
.metric:last-child .track div{background:#556c98}
#explain{font-size:15px;margin-bottom:12px}
@media(max-width:650px){#matrix select{max-width:100%}}
</style></head>"""


def main() -> None:
    opts = ['pandoc','-f','markdown+tex_math_single_backslash','-t','html5','--mathml','--no-highlight']
    doc = subprocess.check_output(opts+['-s','--toc','--toc-depth=2','-H',
        'state-readout/style.html',SOURCE.name],cwd=SOURCE.parent,text=True)
    doc = doc.replace('</head>',STYLE+DESIGN)
    for mark,body in [('<!--plot-->',chart()),('<!--maps-->',benchmark()),('<!--guard-->',sensitivity())]:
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
