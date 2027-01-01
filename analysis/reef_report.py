"""Build an offline, accessible E29 report with embedded experimental comparisons."""
from pathlib import Path
import json
import subprocess
from html import escape
import re

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E29-online.md'
FIRST = ('live','theory','memory','cost','engine','reproduce')
MORE = FIRST+tuple(sorted(p.stem[5:] for p in (ROOT/'analysis').glob('reef_*.md')
                         if p.stem[5:] not in FIRST))


def read(name: str) -> dict:
    return json.loads((ROOT/'analysis/results'/f'reef_{name}.json').read_text())


def comparison() -> str:
    data = read('guided_check')['stats']
    metrics = [('total','全程实付',480,'单位为每人购买的正误反馈。晚入者跳过 10 课，所有人都含回访。'),
               ('online','新课行动',1,'71 门新课，每课先承诺 32 次选择。以反馈前的实际行动计。'),
               ('exceptions_actions','例外行动',1,'仅计算新课中违反通常视角关系的题，先在每名学生内平均。'),
               ('new_zero','开课达标',1,'新课还没收到此次反馈就能达到 80% 的比例。'),
               ('new_first','首次达标',2.5,'新课首次达到 80% 时已付条数，越低越好。此批各臂均无截尾。')]
    nav = ['<section class="chart"><h3>D 组 · 如何选择向老师请教的题？</h3>']
    views = []
    for index,(key,label,maximum,note) in enumerate(metrics):
        checked = 'checked' if index==0 else ''
        nav.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                   f'<label for="tab-{key}">{label}</label>')
        views.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                     f'<div class="group" id="plot-{key}"><small>{note}</small>')
        for title in ('同样先修', '跳过先修'):
            views.append(f'<p style="margin:.75em 0 .1em"><strong>{title}</strong></p>')
            rows = [('late_guided','主动选题','#865d31')] if title=='跳过先修' else [
                        ('guided','主动选题','#047262'), ('count','按个数平分','#48759a'),
                        ('first','首个分歧','#537454'), ('passive','点评实走','#956484'),
                        ('frozen','冻结语义','#607485')]
            for prefix,name,color in rows:
                v,lo,hi = data[prefix]['new_actions' if key=='online' else key]
                def fmt(x):
                    return f'{x:.2%}' if maximum==1 else f'{x:,.2f}'
                assert 0<=v<=maximum
                views.append(f'<div class="bars" title="95% 区间 [{fmt(lo)}, {fmt(hi)}]">'
                             f'<span>{name}</span><div class="track"><div style="width:{v*100/maximum:.4f}%;'
                             f'background:{color}"></div></div><b>{fmt(v)}</b></div>')
        views.append('</div>')
    return ''.join(nav+views+['<small>悬停可读按学生重抽的 95% 区间。晚入者会继续学习，双方有共同的 71 门新课。</small></section>'])


def curve() -> str:
    stats = read('stream_check')['services']
    lines = ['<figure><svg viewBox="-12 0 682 330" width="100%" role="img" '
             'aria-label="C 组共同新课，持续学生首次达标比每课重置快。">'
             '<text x="18" y="21" fill="currentColor" font-size="16">C 组 · 共同新课累计达标率（%）</text>']
    for tick in range(0,6):
        y = 261-42*tick
        lines.append(f'<path d="M55 {y}H646" stroke="#d6e0dd" />'
                     f'<text x="45" y="{y+5}" text-anchor="end" fill="currentColor">{20*tick}</text>')
    for i in range(5):
        x = 100+120*i
        role = ['0 条','1 条','2 条','4 条','8 条'][i]
        lines.append(f'<text x="{x}" y="283" text-anchor="middle" fill="currentColor">{role}</text>')
    for j,(name,color,label) in enumerate([('fresh','#607485','每课重置'),('late_stream','#b0652b','跳过先修'),
                                           ('stream','#057666','持续学习')]):
        pts = []
        for i in range(5):
            v = stats[name]['by'+str((0,1,2,4,8)[i])][0]*100
            x, y = 100+120*i, 261-2.1*v
            pts.append(f'{x},{y:.2f}')
            lines.append(f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}"><title>{label} {v:.2f}</title></circle>')
        pts = ' '.join(pts)
        x = 56+j*205
        lines.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.8" fill="none"/>'
                     f'<path d="M{x} 313h20" stroke="{color}" stroke-width="3"/>'
                     f'<text x="{x+26}" y="318" fill="currentColor" font-size="15">{label}</text>')
    return ''.join(lines+['</svg><figcaption>每组 2,272 门新课。横轴为已付反馈的检查点，非等间距。悬停查看数值。</figcaption></figure>'])



def price() -> str:
    data = read('audit')['guided_check']['stats']
    cost = data['guided']['total'][0]
    extra = data['guided']['alt'][0]
    passive = data['passive']['total'][0]
    return f"""
    <section style="border-left:4px solid #097767;background:#edf5f2;color:#123635;padding:16px 22px">
    <strong>老师的精力账 · D 组</strong>
    <p>11,073 笔已购反馈里，9,133 笔要额外看一对落点。若每道旁题多用 {(passive-cost)*100/extra:.2f}% 的时间，
    仅按平均耗时计算的节省就会消失。</p>
    <label for="extra">旁题相对点评实走的额外耗时　<output id="pct">20%</output></label>
    <input type="range" id="extra" min="0" max="50" step="0.1" value="20"
     style="display:block;width:100%;accent-color:#057666">
    <p id="effort" aria-live="polite"></p>
    <small>拖动查看折算结果。这里假设每次点评实走的耗时为一个单位，未测量真人用时。</small>
    </section>
    <script>
    (()=>{{
      const el=document.getElementById("extra")
      function recalc(){{
        let v=Number(el.value), cost={cost}+{extra}*v/100, gap=cost-{passive}
        document.getElementById("pct").textContent=v.toFixed(1)+"%"
        document.getElementById("effort").textContent="人均折算 "+cost.toFixed(2)+" 次，比点评实走"+
          (gap>0?"多":"少")+Math.abs(gap).toFixed(2)+" 次。"
      }}
      el.addEventListener("input",recalc)
      recalc()
    }})()
    </script>"""


def main() -> None:
    opts = ['pandoc','-f','markdown+tex_math_single_backslash','-t','html5','--mathml','--no-highlight']
    doc = subprocess.check_output(opts+['-s','--toc','--toc-depth=2','-H',
        'state-readout/style.html',SOURCE.name],cwd=SOURCE.parent,text=True)
    doc = doc.replace('</head>',STYLE+'''
<style>
details p{overflow-wrap:anywhere}.bars{grid-template-columns:12em auto 5em}.bars b{white-space:nowrap}
@media(max-width:620px){
 math[display=inline]{display:inline-block;max-width:100%;overflow-x:auto;vertical-align:middle}
 .bars{grid-template-columns:7.4em auto 4.6em;gap:6px;font-size:.88em}
}
</style></head>''')
    for mark,body in [('<!--net-curve-->',curve()),('<!--feedback-chart-->',comparison()),('<!--teacher-price-->',price())]:
        if doc.count(mark)!=1:
            raise ValueError(mark)
        doc = doc.replace(mark,body)
    parts = ['<h2 id="appendices">附录与复验记录</h2><p>点击标题展开。原始记录和程序在工程内。</p>']
    for key in MORE:
        name = 'reef_'+key
        md = (ROOT/'analysis'/f'{name}.md').read_text()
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
        name = 'reef_'+key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()

