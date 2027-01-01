"""Build an offline, accessible E23 report with embedded experimental comparisons."""
from pathlib import Path
import json
import subprocess
from html import escape
import re

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E23-online.md'
FIRST = ('live','theory','scale','engine','loop','reproduce')
MORE = FIRST+tuple(sorted(p.stem[6:] for p in (ROOT/'analysis').glob('inlet_*.md')
                         if p.stem[6:] not in FIRST))


def read(name: str) -> dict:
    return json.loads((ROOT/'analysis/results'/f'inlet_{name}.json').read_text())


def comparison() -> str:
    data = read('confirm')['means']
    labels = [('first','最初三课'),('change','换族前三课'),('bridge','跨族四课'),('last','返回末三课')]
    fields = [('paid','每课反馈',40,'每课上限 60 位，图中刻度至 40。条越短，费用越少。'),
              ('online','行动命中',1,'每课 60 次已承诺行动，含不再购买判词的时刻。'),
              ('n80','首次达标',30,'首达 80% 所需的平均判词数，未达到按 61 计。'),
              ('final','末考整组通过',1,'每组必须通过全部同色干预。')]
    nav = ['<section class="chart"><h3>换到陌生任务，旧经验还有用吗？</h3>']
    graphs = []
    for i,(key,title,limit,note) in enumerate(fields):
        selected = 'checked' if i==0 else ''
        nav.append(f'<input type="radio" name="metric" id="tab-{key}" {selected}>'
                   f'<label for="tab-{key}">{title}</label>')
        graphs.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                      f'<div class="group" id="plot-{key}"><small>{note}</small>')
        for role,desc in labels:
            for arm,label,color in [('cold','不复用','#487b9a'),('joint','复用','#117364')]:
                v = data[arm][role+'_'+key]
                if not 0<=v<=limit:
                    raise ValueError('Bad range')
                unit = f'{v:.2%}' if limit==1 else f'{v:.2f} 条'
                graphs.append(f'<div class="bars"><span>{desc} · {label}</span>'
                              f'<div class="track"><div style="background:{color};width:{v*100/limit:.3f}%">'
                              f'</div></div><b>{unit}</b></div>')
        graphs.append('</div>')
    return ''.join(nav+graphs+['</section>'])


def curve() -> str:
    data = read('verify')['confirm']
    svg = ['<figure style="margin:14px auto"><svg viewBox="0 0 660 310" width="100%" role="img" '
           'aria-label="每课十六条反馈内已达标，联合学生有两千零九十四项，对照一千三百五十九项。">']
    for y in range(0,101,25):
        h = 250-2.0*y
        svg.append(f'<path d="M62 {h}H628" stroke="#dfe6e5"/>'
                   f'<text x="53" y="{h+5}" font-size="15" text-anchor="end" fill="currentColor">{y}%</text>')
    for x in (0,8,16,24,32,40,48,56,60):
        svg.append(f'<text x="{62+9.4*x}" y="274" fill="currentColor" text-anchor="middle">{x}</text>')
    svg.append('<text x="340" y="302" fill="currentColor" text-anchor="middle">已付反馈数</text>')
    for arm,label,color,xpos in [('cold','不跨课复用','#487b9a',260),('joint','复用旧经验','#117364',80)]:
        row = data[arm]
        a = [(int(n),v) for n,v in row['by'].items()]
        pts = ' '.join(f'{62+9.4*n:.1f},{250-200*v/row["trials"]:.1f}' for n,v in a)
        svg.append(f'<text x="{xpos}" y="23" fill="{color}" font-weight="600">{label}</text>'
                   f'<polyline points="{pts}" stroke="{color}" stroke-width="2.7" fill="none"/>')
        for n,v in a:
            x,y = 62+9.4*n,250-200*v/row["trials"]
            svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"><title>{n} 条 · {label} · {v} 项</title></circle>')
            if n==16:
                tx,ty = (x-50,y-9) if arm=='joint' else (x+10,y+19)
                svg.append(f'<text x="{tx}" y="{ty}" font-size="16" fill="{color}">{v/row["trials"]:.1%}</text>')
    return ''.join(svg)+('</svg><figcaption>每组共 2,880 项稳定新课。点为累计首次达标率，连线仅辅助阅读。'
                          '学生按课持续学习，悬停查看计数。</figcaption></figure>')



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
        name = 'inlet_'+key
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
        name = 'inlet_'+key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()
