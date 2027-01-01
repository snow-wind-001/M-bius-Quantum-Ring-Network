"""Build an offline, accessible E26 report with embedded experimental comparisons."""
from pathlib import Path
import json
import subprocess
from html import escape
import re

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E26-online.md'
FIRST = ('live','theory','loop','engine','scale','reproduce')
MORE = FIRST+tuple(sorted(p.stem[8:] for p in (ROOT/'analysis').glob('sounder_*.md')
                         if p.stem[8:] not in FIRST))


def read(name: str) -> dict:
    return json.loads((ROOT/'analysis/results'/f'sounder_{name}.json').read_text())


def comparison() -> str:
    data = read('study_check')['stats']
    stress = read('stress_check')['stats']
    metrics = [('formal','正式结课',1,'新课三处地址全部正确，分母含未通过认证的课程。'),
               ('online','在线行动',1,'每课 48 次行动。当前手先落子再收判词。'),
               ('total','全流付费',2500,'116 课的总账，横轴从 0 到 2,500 条。'),
               ('change','改义通过',1,'每人十次改义回访，结课时三项都要正确。'),
               ('B','B 卷盲测',1,'16 个未教过的新句组合，不向学生反馈。')]
    nav = ['<section class="chart"><h3>什么条件下值得学习权重？</h3>']
    views = []
    for index,(key,label,maximum,note) in enumerate(metrics):
        checked = 'checked' if index==0 else ''
        nav.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                   f'<label for="tab-{key}">{label}</label>')
        views.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                     f'<div class="group" id="plot-{key}"><small>{note}</small>')
        for group,suffix,title in ((data,'','预算交替'),(stress,'16','每课最多 16 条'),(stress,'48','每课最多 48 条')):
            views.append(f'<p style="margin:.75em 0 .1em"><strong>{title}</strong></p>')
            for prefix,name,color in [('off','仅正式记忆','#607485'),('soft','固定软提示','#865d31'),
                                      ('equal','等权混合','#48759a'),('learn','学习权重','#047262')]:
                v,lo,hi = group[prefix+suffix][key]
                def fmt(x):
                    return f'{x:.2%}' if maximum==1 else f'{x:,.1f}'
                assert 0<=v<=maximum
                views.append(f'<div class="bars" title="95% 区间 [{fmt(lo)}, {fmt(hi)}]">'
                             f'<span>{name}</span><div class="track"><div style="width:{v*100/maximum:.4f}%;'
                             f'background:{color}"></div></div><b>{fmt(v)}</b></div>')
        views.append('</div>')
    return ''.join(nav+views+['<small>交替与固定额度使用不同的 32 名学生。同组按学生配对，悬停可读区间。</small></section>'])


def curve() -> str:
    stats = read('fund_check')['stats']
    lines = ['<figure><svg viewBox="-12 0 682 330" width="100%" role="img" '
             'aria-label="平均 18 条额度的三种不同调度下，逐阶段正式成绩。">'
             '<text x="18" y="21" fill="currentColor" font-size="16">正式结课正确率</text>']
    for tick in range(0,101,20):
        y = 261-2.14*tick
        lines.append(f'<path d="M55 {y}H646" stroke="#d6e0dd" />'
                     f'<text x="45" y="{y+5}" text-anchor="end" fill="currentColor">{tick}%</text>')
    for i in range(6):
        x = 80+106*i
        role = 'AB'[i%2]+str(i//2+1)
        lines.append(f'<text x="{x}" y="283" text-anchor="middle" fill="currentColor">{role}</text>')
    for j,(name,color,label) in enumerate([('fixed18','#607485','每课固定上限'),('pool18','#b0652b','给后续每课留 12 条'),
                                           ('roll18','#057666','最多借六课')]):
        pts = []
        for i in range(6):
            v = stats[name][f's{i}_formal'][0]
            x, y = 80+106*i, 261-214*v
            pts.append(f'{x},{y:.2f}')
            lines.append(f'<circle cx="{x}" cy="{y:.2f}" r="5" fill="{color}"><title>{label} {v:.2%}</title></circle>')
        pts = ' '.join(pts)
        x = 56+j*205
        lines.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.8" fill="none"/>'
                     f'<path d="M{x} 313h20" stroke="{color}" stroke-width="3"/>'
                     f'<text x="{x+26}" y="318" fill="currentColor" font-size="15">{label}</text>')
    return ''.join(lines+['</svg><figcaption>平均每课 18 条，六阶段各 16 道新课。A1 表示第一次接触 A，B3 表示第三次接触 B。悬停可读各点。</figcaption></figure>'])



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
        name = 'sounder_'+key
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
        name = 'sounder_'+key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()

