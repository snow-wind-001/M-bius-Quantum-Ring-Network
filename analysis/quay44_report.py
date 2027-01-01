"""Build the E44 offline report. Calculations read locked local result files."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E44-online.md'
FIRST = tuple('quay44_'+k for k in ('live','audit','cycle_audit','fold_theory','bound',
                                     'certificate','panel_audit','reproduce'))
MORE = FIRST + tuple(sorted(p.stem for p in (ROOT/'analysis').glob('quay44_*.md')
                            if p.stem not in FIRST))


def result(name: str) -> dict:
    """Read the recorded data. Interactive controls only select existing entries."""
    return json.loads((ROOT/f'analysis/results/quay44_{name}.json').read_bytes())


def chart() -> str:
    """Pair every role and strategy with its own realized feedback cost."""
    raw = result('stream')
    series = {}
    for w in ('stable','shift'):
        series[w] = {}
        for stage in ('all','early','middle','late'):
            rows = []
            for m,title in [('bank','含义收益'),('joint','联合互信息'),('random','随机第二问'),('solo','逐课重学')]:
                a = raw[w]['recognition'][stage][m]
                q = raw[w]['observed'][m][stage]
                rows.append([title,a['n'],a['name'][1],q['held'],q['cost']])
            series[w][stage] = rows
    return """
<section id="curve" class="display" aria-labelledby="m1">
<h3 id="m1">听懂简称之后，有多少门课能通过？</h3>
<div class="controls">
<label>简称 <select id="condition"><option value="shift">改义再恢复</option><option value="stable">始终稳定</option></select></label>
<label>课程 <select id="phase"><option value="middle">中段</option><option value="early">前段</option><option value="late">末段</option><option value="all">全部</option></select></label>
</div>
<div id="numbers" aria-live="polite"></div>
<small>条形长度为第二答后判对简称的比例。通过按结课独立卷至少 80% 计。教学数为该组实付总数，每阶段另有 144 条只读回访，全部三阶段为 432 条。</small>
</section>
<script>
(()=>{
 const data=DATA, c=document.getElementById('condition'), p=document.getElementById('phase');
 function draw(){
  let h='<div class="metric legend"><span>选题</span><span>二答</span><span>含义判对</span><span>通过</span><span>教学</span></div>';
  for(const [title,n,hits,held,cost] of data[c.value][p.value]){
    h+='<div class="metric"><span>'+title+'</span><div class="track"><div style="width:'+100*hits/n+'%"></div></div><b>'+hits+' / '+n+'</b><b>'+held+'</b><b>'+cost+'</b></div>';
  }
  document.getElementById('numbers').innerHTML=h
 }
 c.onchange=p.onchange=draw;draw();
})();
</script>""".replace('DATA',json.dumps(series,ensure_ascii=False))


def benchmark() -> str:
    """Select chronological or condition-specific aggregates without regrouping learners."""
    study = result('cycle')
    data = {}
    groups = [('all','全部 18 门'),('first_nine','前九门'),('last_nine','后九门'),
              ('initial','首次出现'),('stable','稳定延续'),('change','未预告改义'),
              ('conflict','同名冲突'),('recovery','恢复原义')]
    groups += [('period'+str(k),f'第 {k} 阶段') for k in range(1,7)]
    for key,_ in groups:
        rows = []
        for m,title in [('linked','关联先验'),('free','均匀映射'),('target','三来源'),('solo','逐课重学')]:
            q = study['estimate'][m][key]
            rows.append([title,q['count'],q['passed'],q['tuition'],q['stable'][0]])
        data[key] = rows
    options = ''.join(f'<option value="{k}">{name}</option>' for k,name in groups)
    return """
<section id="matrix" class="display" aria-labelledby="m2">
<h3 id="m2">旧经验在哪些阶段能省问？</h3>
<label>按课程或事件查看 <select id="group">OPTIONS</select></label>
<div id="grid" aria-live="polite"></div>
<small>条形长度表示通过率。教学为该时期实际购买的答复，不含每三课八次回访。用时为平均持续达标所需的反馈数，未达到记 5。两次恢复各包含三课，冲突只包含三课。</small>
</section>
<script>
(()=>{
 const data=DATA,s=document.getElementById('group');
 function draw(){
  let h='<div class="metric legend"><span>模型</span><span>通过</span><span>通过 / 总数</span><span>教学</span><span>用时</span></div>';
  for(const [title,n,hits,fee,stable] of data[s.value]){
   h+='<div class="metric"><span>'+title+'</span><div class="track"><div style="width:'+100*hits/n+'%"></div></div><b>'+hits+' / '+n+'</b><b>'+fee+'</b><b>'+stable.toFixed(2)+'</b></div>';
  }
  document.getElementById('grid').innerHTML=h
 }
 s.onchange=draw;draw();
})();
</script>""".replace('DATA',json.dumps(data,ensure_ascii=False)).replace('OPTIONS',options)


def sensitivity() -> str:
    sizes = result('fold')['history_bytes']
    return """
<section id="mix" class="display" aria-labelledby="m3">
<h3 id="m3">何时释放证据块才会节省空间？</h3>
<label for="lesson">学完第 <b id="value"></b> 门</label>
<input type="range" id="lesson" min="1" max="27" value="25" step="1">
<div id="sizes" aria-live="polite"></div>
<div class="legendkey"><i></i>旧行为记录　<i></i>推断所需的证据或统计量</div>
<small>单位为字节，取 18 名学生封课时的最大常驻学习数组。蓝色部分仍按每六课扩增。未包含审批临时内存、棋面模型、Qwen、私有日志或 Python 对象。</small>
</section>
<script>
(()=>{
 const v=DATA,s=document.getElementById('lesson');
 function draw(){
   let b=384*Math.ceil(s.value/6),h='';
   document.getElementById('value').textContent=s.value;
   v[s.value-1].forEach((t,i)=>{
     h+='<div class="metric bound"><span>'+['按需转换','保留证据','滚动统计'][i]+'</span><div class="track"><div style="width:'+b/24+'%"></div><div style="width:'+(t-b)/24+'%"></div></div><b>'+t+'</b></div>';
   });
   document.getElementById('sizes').innerHTML=h
 }
 s.oninput=draw;draw();
})();
</script>""".replace('DATA',json.dumps(sizes))


DESIGN = """
<style>
p,li{overflow-wrap:anywhere}
.display{background:#f0f6f3;border:1px solid #d4e3dc;border-radius:12px;margin:22px 0;padding:18px 24px}
.display h3{margin:0 0 12px}.controls{display:flex;gap:8px 17px;flex-wrap:wrap;margin-bottom:16px}
.display input{display:block;width:100%;margin:8px 0 15px;accent-color:#067662}
.display select{padding:5px 8px;border-radius:5px;color:#154c45;background:white;border:1px solid #a3bbb7;font:inherit}
.display label{font-size:15px;color:#28514c}.display small{display:block;margin-top:14px;line-height:1.6;color:#465b58}
.metric{display:grid;grid-template-columns:6em 1fr 5.4em 3.6em 3.6em;gap:12px;align-items:center;margin:10px 0;line-height:1.55;font-size:15px;font-variant-numeric:tabular-nums}
.bound{grid-template-columns:6em 1fr 5.4em}.metric b{text-align:right;white-space:nowrap;color:#163e3a}
.metric .track{border-radius:3px;background:#d7e4df}.metric .track div{background:#147663}
.bound:nth-child(2) .track div{background:#4c679c}
.metric.legend{padding:6px 0;border-bottom:1px solid #c6d8d2;color:#526865}
.legend span:nth-child(n+3){text-align:right}
@media(max-width:650px){
.display{padding:12px}.display label{font-size:14px}.metric{font-size:12px;gap:4px;grid-template-columns:5.1em minmax(8px,1fr) 5.4em 3.1em 3.1em}
.bound{grid-template-columns:6em 1fr 5em}.display small{font-size:13px}
math[display=inline]{max-width:100%;display:inline-block;overflow-x:auto;vertical-align:middle}
}
.metric .track,.metric .track div{height:10px;border-radius:4px}
.metric:last-child .track div{background:#556c98}
#mix .track{display:flex}
#mix .track div:first-child,.legendkey i:first-child{background:#556c98}
#mix .track div+div,.legendkey i+i{background:#147663}
.legendkey{font-size:13px;color:#415d58}.legendkey i{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px}
@media(max-width:395px){.metric:not(.bound){font-size:11px;gap:6px}}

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
