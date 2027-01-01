"""Build an offline, accessible E25 report with embedded experimental comparisons."""
from pathlib import Path
import json
import subprocess
from html import escape
import re

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E25-online.md'
FIRST = ('live','theory','loop','engine','scale','reproduce')
MORE = FIRST+tuple(sorted(p.stem[6:] for p in (ROOT/'analysis').glob('shoal_*.md')
                         if p.stem[6:] not in FIRST))


def read(name: str) -> dict:
    return json.loads((ROOT/'analysis/results'/f'shoal_{name}.json').read_text())


def comparison() -> str:
    data = read('budget')['stats']
    metrics = [('formal','正式结课',1,'96 个新组合，三处同时正确才通过。'),
               ('online','在线行动',1,'先落子，随后才有机会购买当步判词。'),
               ('paid','实际反馈',24,'新课平均实付。横轴从 0 到 24 条。'),
               ('change','改义回访',1,'10 次改义后重新教学，当次结课三处都正确。'),
               ('B','新主题盲测',1,'新主题 B 的 16 题，教学中未出现的句子与组合。')]
    nav = ['<section class="chart"><h3>同样的预算，未认证证据有帮助吗？</h3>']
    views = []
    for index,(key,label,maximum,note) in enumerate(metrics):
        checked = 'checked' if index==0 else ''
        nav.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                   f'<label for="tab-{key}">{label}</label>')
        views.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                     f'<div class="group" id="plot-{key}"><small>{note}</small>')
        for n in (16,24,32,48):
            views.append(f'<p style="margin:.75em 0 .1em"><strong>每课上限 {n} 条</strong></p>')
            for prefix,name,color in [('off','仅正式记忆','#607485'),('soft','加入临时提示','#0b7665')]:
                if prefix+str(n) not in data:
                    continue
                v,lo,hi = data[prefix+str(n)][key]
                def fmt(x):
                    return f'{x:.2%}' if maximum==1 else f'{x:.2f} 条'
                assert 0<=v<=maximum
                views.append(f'<div class="bars" title="95% 区间 [{fmt(lo)}, {fmt(hi)}]">'
                             f'<span>{name}</span><div class="track"><div style="width:{v*100/maximum:.3f}%;'
                             f'background:{color}"></div></div><b>{fmt(v)}</b></div>')
        views.append('</div>')
    return ''.join(nav+views+['<small>16 条仅运行提示组。每课都走完三盘。悬停查看学生均值的 95% 区间。</small></section>'])


def curve() -> str:
    results = read('budget')['stats']
    lines = ['<figure><svg viewBox="0 0 650 308" width="100%" role="img" '
             'aria-label="48 条上限，A 和 B 两域每次返回时的平均反馈费用。">'
             '<text x="12" y="21" fill="currentColor" font-size="16">新课人均判词数</text>']
    for tick in (0,5,10,15,20,25,30):
        y=258-7*tick
        lines.append(f'<path d="M40 {y}H635" stroke="#d6e0dd" />'
                     f'<text x="28" y="{y+5}" text-anchor="end" fill="currentColor">{tick}</text>')
    for i in range(6):
        val = results['off48'][f's{i}_paid'][0]
        x = 65+99*i
        y = 258-7*val
        col = '#bc672a' if i%2 else '#07766a'
        role = 'AB'[i%2]+str(i//2+1)
        lines.append(f'<rect x="{x}" y="{y}" width="53" height="{7*val}" rx="3" fill="{col}"/>'
                     f'<text x="{x+26}" y="{y-10}" fill="{col}" font-weight="600" '
                     f'text-anchor="middle">{val:.2f}</text>'
                     f'<text x="{x+26}" y="284" text-anchor="middle" fill="currentColor">{role}</text>')
    return ''.join(lines+['</svg><figcaption>独立预算实验中仅用正式记忆，每课上限 48 条。'
                          '每个柱含 32 名学生各 16 个新组合，按相同颜色比较同一领域的三次访问。</figcaption></figure>'])


def main() -> None:
    opts = ['pandoc','-f','markdown+tex_math_single_backslash','-t','html5','--mathml','--no-highlight']
    doc = subprocess.check_output(opts+['-s','--toc','--toc-depth=2','-H',
        'state-readout/style.html',SOURCE.name],cwd=SOURCE.parent,text=True)
    doc = doc.replace('</head>',STYLE+'''
<style>
details p{overflow-wrap:anywhere}.bars{grid-template-columns:12em auto 5em}.bars b{white-space:nowrap}
@media(max-width:620px){
 math[display=inline]{display:inline-block;max-width:100%;overflow-x:auto;vertical-align:middle}
 .bars{grid-template-columns:9.4em auto 4.4em;gap:6px;font-size:.88em}
}
</style></head>''')
    for mark,body in [('<!--net-curve-->',curve()),('<!--feedback-chart-->',comparison())]:
        if doc.count(mark)!=1:
            raise ValueError(mark)
        doc = doc.replace(mark,body)
    parts = ['<h2 id="appendices">附录与复验记录</h2><p>点击标题展开。原始记录和程序在工程内。</p>']
    for key in MORE:
        name = 'shoal_'+key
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
        name = 'shoal_'+key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()

