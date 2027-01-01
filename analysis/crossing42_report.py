"""Build the E42 offline report. Calculations read locked local result files."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E42-online.md'
FIRST = tuple('crossing42_'+k for k in ('theory','live','audit','compact','inputs','shape',
                                        'scale_audit','reproduce'))
MORE = FIRST + tuple(sorted(p.stem for p in (ROOT/'analysis').glob('crossing42_*.md')
                            if p.stem not in FIRST))


def chart() -> str:
    """Use logged milestone counts. Changing the slider never simulates a policy."""
    entries = [('B','stream',[('bank','继承'),('solo','逐课重学'),('five','固定五次'),
                             ('same','同题重置'),('vote','同题计数')]),
               ('C','select',[('bank','两端排序'),('solo','逐课重学'),('fr','只改更新'),
                             ('rf','只改选题'),('ff','两端四图'),('risk','判断风险'),('first','固定两点')])]
    rows = {'B': [], 'C': []}
    for group, prefix, arms in entries:
        source = ROOT/'analysis/results'/f'crossing42_{prefix}.json'
        observed = json.loads(source.read_bytes())['observed']
        for arm, label in arms:
            details = observed[arm]
            for item in details.values():
                assert len(item['stable']) == len(item['n80']) == 17
                assert item['stable'][-1] == item['held'] and item['n80'][-1] == item['reached']
            rows[group].append([label, details])
    return """
<section class="display" id="curve" aria-labelledby="curve-title">
<h3 id="curve-title">收到几次反馈后能过线？</h3>
<div class="controls">
<label>任务 <select id="world"><option value="B">B　独立实走与重放</option><option value="C">C　固定菜单</option></select></label>
<label>阶段 <select id="stage"><option value="all">九课合计</option><option value="early">前三课</option><option value="middle">中三课</option><option value="late">末三课</option></select></label>
<label>判据 <select id="when"><option value="stable">持续过线</option><option value="n80">曾经过线</option></select></label>
</div>
<label for="paid">每门课的反馈次数上限为 <b id="mark"></b> 次</label>
<input id="paid" type="range" min="0" max="16" value="16" step="1">
<div id="numbers" aria-live="polite"></div>
<small>横条为所选阶段全部课程中的达标比例。右侧列出该阶段完整的教学支出，滑块只查询实际轨迹。提前停问后沿用结课成绩。持续过线由结课后回看整条轨迹确定。B 的后两行只重放继承组题目。C 每课五次，使用旧卷生成回答，并无增量实走。</small>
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
    values = []
    for panel in ('exam','online'):
        rows = []
        for name,title in [('static','静态棋形'),('full','逐手基准'),('rank','排序'),
                           ('joint','联合估计'),('shape','棋形替换'),('repeat','重复旧样本'),
                           ('more','增加新样本')]:
            suffix = 'scaled' if name in ('repeat','more') else 'score'
            src = ROOT/'analysis/results'/f'crossing42_{suffix}.json'
            v = json.loads(src.read_bytes())[panel]['scores']['change'][name]
            rows.append([title,[v['accuracy'][0]]+v['per_task']])
        values.append(rows)
    return """
<section class="display" id="matrix" aria-labelledby="chartTitle">
<h3 id="chartTitle">指定过去时刻，判断能改进多少？</h3>
<div class="controls"><label>盲卷 <select id="exam"><option>空间卷</option><option>在线卷</option></select></label>
<label>任务 <select id="scope"><option>全部六项变化</option></select></label></div>
<div id="grid" aria-live="polite"></div>
<small>满格为 100%，橙线为 80%。各组均给出真实查询，末两组的训练步数为前五组的四倍。横条显示正确率点估计，不含置信区间。</small>
</section>
<script>
(()=>{
 const rows=DATA;
 const sel=document.getElementById('scope');
 for (const k of ['四手变化','八手变化'])
   for(const v of ['本点','十字邻域','斜邻域'])sel.add(new Option(k+' · '+v));
 function render(){
   let html='';
   for(const [title,arr] of rows[document.getElementById("exam").selectedIndex]){
     const p=arr[sel.selectedIndex]*100;
     html+='<div class="metric bound"><span>'+title+'</span><div class="track"><div style="width:'+p+'%"></div></div><b>'+p.toFixed(2)+'%</b></div>'
   }
   document.getElementById('grid').innerHTML=html
 }
 sel.oninput=render;document.getElementById('exam').oninput=render;render()
})();
</script>""".replace('DATA',json.dumps(values,ensure_ascii=False))


def sensitivity() -> str:
    """Count lessons at fixed post hoc thresholds. Never change the training rule."""
    sweep = json.loads((ROOT/'analysis/results/crossing42_transfer.json').read_bytes())['sweep']
    data = [[t,sweep[k]] for k,t in [('bank','继承'),('solo','逐课重学'),('five','固定五次'),
                                    ('same','同题重置')]]
    return """
<section class="display" id="mix" aria-labelledby="guardTitle">
<h3 id="guardTitle">通过线提高一点，结论还成立吗？</h3>
<label for="threshold">当前通过线 <b id="value"></b></label>
<input type="range" id="threshold" min="75" max="85" step="1" value="80">
<div id="explain" aria-live="polite"></div>
<small>固定 E42B 的课程与全部支付，只重新计数。持续达标用时以反馈次数计，失败仍记 17。正式验收线固定为 80%。</small>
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
#matrix .track{position:relative}#matrix .track::after{content:'';position:absolute;top:0;bottom:0;left:80%;border-left:2px solid #da8731}
#matrix .bound:last-child .track div{background:#147663}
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
