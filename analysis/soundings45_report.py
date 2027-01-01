"""Build the E45 offline report. Calculations read locked local result files."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E45-online.md'
FIRST = tuple('soundings45_'+k for k in ('fusion_audit','trace_audit','matched','readout','bound',
                                         'head','live','coach','reproduce'))
MORE = FIRST + tuple(sorted(p.stem for p in (ROOT/'analysis').glob('soundings45_*.md')
                            if p.stem not in FIRST))


def result(name: str) -> dict:
    """Read the recorded data. Interactive controls only select existing entries."""
    return json.loads((ROOT/f'analysis/results/soundings45_{name}.json').read_bytes())


def panel(identifier: str, title: str, control: str, outlet: str,
          body: str, caption: str, data: dict) -> str:
    """Embed result counts, with no network or execution dependency."""
    return (f'<section class="display" id="{identifier}"><h3>{title}</h3>{control}'
            f'<div id="{outlet}" aria-live="polite"></div><small>{caption}</small></section>'
            '<script>(()=>{const data='+json.dumps(data,ensure_ascii=False)+r""";
const metric=(name,n,den,extra,last)=>'<div class="metric"><span>'+name+
 '</span><div class="track"><div style="width:'+100*n/den+'%"></div></div><b>'+
 n+' / '+den+'</b><b>'+extra+'</b><b>'+last+'</b></div>'
const legend=(label,c,d)=>'<div class="metric legend"><span>学生</span><span></span><span>'+
 label+'</span><span>'+c+'</span><span>'+d+'</span></div>'
const select=document.querySelector('#ID select,#ID input')
function draw(){
 const k=select.value
 let h=''
""".replace('ID',identifier)+body+
            f'document.getElementById("{outlet}").innerHTML=h;'+
            '}select.onchange=select.oninput=draw;draw()})();</script>')


NAMES = {'both':'两轴继承','alias':'只继承简称','reset':'逐课重学','hard':'锁定中文'}


def chart() -> str:
    rows = result('stream')['estimate']
    labels = {'pair_memory':'跨帧继承','pair_fresh':'跨帧重学','more_memory':'原图继承',
              'more_fresh':'原图重学','pair_joint':'信息继承','pair_reset':'信息重学'}
    series = {label:{g:[r['passed'],r['count'],r['cost'][0],r['stable'][0]]
                     for g,r in rows[m].items()} for m,label in labels.items()}
    keys = dict(novel='第六段 · 新组合 C',all='全程',change='两次改义',recovery='两次恢复',
                period1='第一段 · 初识 A',period2='第二段 · 改义 B',period3='第三段 · 恢复 A',
                period4='第四段 · 改义 B',period5='第五段 · 恢复 A')
    opts = ''.join(f'<option value="{k}">{v}</option>' for k,v in keys.items())
    return panel('curve','同一批学生在不同阶段的表现',
                 f'<label>课程阶段　<select id="phase">{opts}</select></label>',
                 'numbers',"""
 h=legend('结课通过','付费','持续')
 for(const [label,row] of Object.entries(data)){
   const [yes,n,bill,stable]=row[k]
   h+=metric(label,yes,n,bill.toFixed(2),stable.toFixed(2))
 }
""",'条形为结课通过率。付费和持续达标用时按每课答复数计，未达记 5。前四组按预期行动收益选题，末两组用跨帧图按互信息选题。',series)


def benchmark() -> str:
    rows = result('fusion')['groups']
    series = {label:{g:[r['passed'],r['n'],r['recognition'][2][1],r['one']]
                     for g,r in rows[m].items()} for m,label in NAMES.items()}
    keys = dict(initial_error='初始误读',initial_correct='初始正确',all='全部课程',first='前 3 课',
                middle='中间 3 课',late='末 3 课',lowest='分差最低档',second='分差次低档')
    opts = ''.join(f'<option value="{k}">{v}</option>' for k,v in keys.items())
    return panel('matrix','认对中文范围，能否同时通过棋局考试？',
                 f'<label>所选课程　<select id="group">{opts}</select></label>',
                 'grid',"""
 h=legend('结课通过','认对','一答')
 for(const [label,row] of Object.entries(data))h+=metric(label,...row[k])
""",'条形为结课通过率。认对按结课区域的边际概率首选计。一答指只买一次答案即停问。后两列均为课数。相同措辞重复出现。',series)


def sensitivity() -> str:
    rows = result('fusion')['groups']
    return panel('mix','第一次跨过 80% 的时间',
        '<label>最多计入 <strong id="step"></strong> 条答复'
        '<input type="range" id="lesson" min="0" max="4" value="2" step="1"></label>',
        'sizes',"""
 document.getElementById('step').textContent=k
 h=legend('曾达标','占比','未达')
 for(const [label,row] of Object.entries(data)){
   const n=row[k]
   h+=metric(label,n,162,(100*n/162).toFixed(0)+'%',162-n)
 }
""",'按每课自身实际轨迹累计，0 表示尚未买答。已停问的课沿用最后成绩。部分课曾经达标又失守，结课通过请看上图。每组 162 门。', {label:rows[m]['all']['reached'] for m,label in NAMES.items()})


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
