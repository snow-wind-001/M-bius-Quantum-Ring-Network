"""Build an offline, accessible E27 report with embedded experimental comparisons."""
from pathlib import Path
import json
import subprocess
from html import escape
import re

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E27-online.md'
FIRST = ('live','theory','cost','loop','engine','scale','reproduce')
MORE = FIRST+tuple(sorted(p.stem[8:] for p in (ROOT/'analysis').glob('buoyant_*.md')
                         if p.stem[8:] not in FIRST))


def read(name: str) -> dict:
    return json.loads((ROOT/'analysis/results'/f'buoyant_{name}.json').read_text())


def comparison() -> str:
    data = read('guard_check')['stats']
    metrics = [('total','全课实付',350,'每名学生的 60 课总费用，包含回访。横轴从 0 至 350 条。'),
               ('online','新课行动',1,'新组合每课 32 次真实选择，先走后问。'),
               ('end','结课达标',1,'新课结尾，独立局面同分和异分两层各至少 80%。'),
               ('certified','解释唯一',1,'结课后，已有证据只允许一个解释的比例。'),
               ('blind','预留措辞',1,'三段都用原词库预留说法，独立局面两层达标。'),
               ('extra','新增措辞',1,'三段都换成新增说法。固定一套 96 题，重复同一答案不增加独立证据。')]
    nav = ['<section class="chart"><h3>相同 32 条流，学生省了多少，又保留了什么？</h3>']
    views = []
    for index,(key,label,maximum,note) in enumerate(metrics):
        checked = 'checked' if index==0 else ''
        nav.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                   f'<label for="tab-{key}">{label}</label>')
        views.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                     f'<div class="group" id="plot-{key}"><small>{note}</small>')
        for group,suffix,title in ((data,'','对照'), (data,'','共享旧课')):
            views.append(f'<p style="margin:.75em 0 .1em"><strong>{title}</strong></p>')
            rows = [('static','冻结原模型','#607485'),('local','每课重置','#865d31')] if title=='对照' else [
                        ('resolved','只留确定值','#48759a'), ('guard','保留未决约束','#047262'),
                        ('ask','分歧全问','#537454'), ('kernel','核岭修正','#956484'),
                        ('residual','局部修正','#b05a36')]
            for prefix,name,color in rows:
                v,lo,hi = group[prefix+suffix][key]
                def fmt(x):
                    return f'{x:.2%}' if maximum==1 else f'{x:,.1f}'
                assert 0<=v<=maximum
                views.append(f'<div class="bars" title="95% 区间 [{fmt(lo)}, {fmt(hi)}]">'
                             f'<span>{name}</span><div class="track"><div style="width:{v*100/maximum:.4f}%;'
                             f'background:{color}"></div></div><b>{fmt(v)}</b></div>')
        views.append('</div>')
    return ''.join(nav+views+['<small>悬停可读按学生重抽的 95% 区间。原模型不提问，不能拿零费用作节费基线。</small></section>'])


def curve() -> str:
    stats = read('guard_check')['stats']
    lines = ['<figure><svg viewBox="-12 0 682 330" width="100%" role="img" '
             'aria-label="新课每阶段的平均实付，先修与晚入学的差距逐渐缩小。">'
             '<text x="18" y="21" fill="currentColor" font-size="16">每门新课的平均实付判词</text>']
    for tick in range(0,7):
        y = 261-35*tick
        lines.append(f'<path d="M55 {y}H646" stroke="#d6e0dd" />'
                     f'<text x="45" y="{y+5}" text-anchor="end" fill="currentColor">{tick}</text>')
    for i in range(4):
        x = 96+166*i
        role = '阶段 '+str(i+1)
        lines.append(f'<text x="{x}" y="283" text-anchor="middle" fill="currentColor">{role}</text>')
    for j,(name,color,label) in enumerate([('local','#607485','每课重置'),('late','#b0652b','晚入学'),
                                           ('guard','#057666','全程学习')]):
        pts = []
        for i in range(int(name=='late'),4):
            v = stats[name][f's{i}_paid'][0]
            x, y = 96+166*i, 261-35*v
            pts.append(f'{x},{y:.2f}')
            lines.append(f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}"><title>{label} {v:.2f}</title></circle>')
        pts = ' '.join(pts)
        x = 56+j*205
        lines.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.8" fill="none"/>'
                     f'<path d="M{x} 313h20" stroke="{color}" stroke-width="3"/>'
                     f'<text x="{x+26}" y="318" fill="currentColor" font-size="15">{label}</text>')
    return ''.join(lines+['</svg><figcaption>每阶段 12 门新课，不含回访。晚入学者跳过整个首阶段。悬停可读各点。</figcaption></figure>'])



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
        name = 'buoyant_'+key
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
        name = 'buoyant_'+key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()

