"""Build an offline, accessible E28 report with embedded experimental comparisons."""
from pathlib import Path
import json
import subprocess
from html import escape
import re

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E28-online.md'
FIRST = ('live','theory','all','loop','engine','revision','reproduce')
MORE = FIRST+tuple(sorted(p.stem[5:] for p in (ROOT/'analysis').glob('dune_*.md')
                         if p.stem[5:] not in FIRST))


def read(name: str) -> dict:
    return json.loads((ROOT/'analysis/results'/f'dune_{name}.json').read_text())


def comparison() -> str:
    data = read('early_check')['stats']
    metrics = [('total','全程实付',270,'单位为每人购买的正误反馈。晚入者跳过 10 课，所有人都含回访。'),
               ('online','新课行动',1,'71 门新课，每课先承诺 32 次选择。以反馈前的实际行动计。'),
               ('exceptions_actions','例外行动',1,'仅计算新课中违反通常视角关系的题，先在每名学生内平均。'),
               ('new_zero','开课达标',1,'新课还没收到此次反馈就能达到 80% 的比例。'),
               ('new_first','首次达标',2.5,'新课首次达到 80% 时已付条数，越低越好。此批各臂均无截尾。')]
    nav = ['<section class="chart"><h3>第六批 · 提早核验要多问几次？</h3>']
    views = []
    for index,(key,label,maximum,note) in enumerate(metrics):
        checked = 'checked' if index==0 else ''
        nav.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                   f'<label for="tab-{key}">{label}</label>')
        views.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                     f'<div class="group" id="plot-{key}"><small>{note}</small>')
        for title in ('同样先修', '跳过先修'):
            views.append(f'<p style="margin:.75em 0 .1em"><strong>{title}</strong></p>')
            rows = [('late_early','及早核验','#865d31')] if title=='跳过先修' else [
                        ('early','及早核验','#047262'), ('vote','多路径表决','#48759a'),
                        ('half','折中核验','#537454'), ('forest','仅用树路径','#956484'),
                        ('separate','禁用组合','#607485')]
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
    stats = read('island_check')['stats']
    lines = ['<figure><svg viewBox="-12 0 682 330" width="100%" role="img" '
             'aria-label="第二批，局部验证组建立跨组路径后每门新课付费降到一条。">'
             '<text x="18" y="21" fill="currentColor" font-size="16">第二批 · 每门新课的平均实付判词</text>']
    for tick in range(0,5):
        y = 261-52*tick
        lines.append(f'<path d="M55 {y}H646" stroke="#d6e0dd" />'
                     f'<text x="45" y="{y+5}" text-anchor="end" fill="currentColor">{tick}</text>')
    for i in range(5):
        x = 100+120*i
        role = ['组内新边','无关任务','跨组桥接','回到原组','跨组新边'][i]
        lines.append(f'<text x="{x}" y="283" text-anchor="middle" fill="currentColor">{role}</text>')
    for j,(name,color,label) in enumerate([('separate','#607485','禁用组合'),('shuffle','#b0652b','打乱先修'),
                                           ('island','#057666','局部验证')]):
        pts = []
        for i in range(5):
            v = stats[name][f's{i+1}_paid'][0]/8
            x, y = 100+120*i, 261-52*v
            pts.append(f'{x},{y:.2f}')
            lines.append(f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}"><title>{label} {v:.2f}</title></circle>')
        pts = ' '.join(pts)
        x = 56+j*205
        lines.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.8" fill="none"/>'
                     f'<path d="M{x} 313h20" stroke="{color}" stroke-width="3"/>'
                     f'<text x="{x+26}" y="318" fill="currentColor" font-size="15">{label}</text>')
    return ''.join(lines+['</svg><figcaption>每阶段 8 门新课，不含先修与回访。三组先修各付 60 条。悬停可读各点。</figcaption></figure>'])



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
    for mark,body in [('<!--net-curve-->',curve()),('<!--feedback-chart-->',comparison())]:
        if doc.count(mark)!=1:
            raise ValueError(mark)
        doc = doc.replace(mark,body)
    parts = ['<h2 id="appendices">附录与复验记录</h2><p>点击标题展开。原始记录和程序在工程内。</p>']
    for key in MORE:
        name = 'dune_'+key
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
        name = 'dune_'+key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()

