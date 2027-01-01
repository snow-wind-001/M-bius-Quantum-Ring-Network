"""Build an offline, accessible E24 report with embedded experimental comparisons."""
from pathlib import Path
import json
import subprocess
from html import escape
import re

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E24-online.md'
FIRST = ('live','theory','scale','engine','loop','rescue','compact','reproduce')
MORE = FIRST+tuple(sorted(p.stem[7:] for p in (ROOT/'analysis').glob('lagoon_*.md')
                         if p.stem[7:] not in FIRST))


def read(name: str) -> dict:
    return json.loads((ROOT/'analysis/results'/f'lagoon_{name}.json').read_text())


def comparison() -> str:
    groups = [('primary','固定留出'),('ordinary','轮换留出'),('conflict','另有例外')]
    keys = [('paid','每课反馈',36,'每课上限 48 位。这里以 36 为显示上限。'),
            ('online','在线命中',1,'实际行动在收到当步澄清的判词之前提交。'),
            ('n80','首次达标',18,'本课初始即正确记为零，始终没有达到的记为 49。'),
            ('transfer','未教组合',1,'每组 32 名学生，每人 16 条三句指令，三个角色同时正确才算通过。')]
    d = read('guard')
    study = {'primary':read('study')['means'],**{k:z['means'] for k,z in d.items()}}
    nav = ['<section class="chart"><h3>反馈花在哪里，哪些知识能用到新句子上？</h3>']
    views = []
    for i,(k,label,limit,note) in enumerate(keys):
        checked = 'checked' if not i else ''
        nav.append(f'<input type="radio" name="metric" id="tab-{k}" {checked}>'
                   f'<label for="tab-{k}">{label}</label>')
        views.append(f'<style>#tab-{k}:checked ~ #plot-{k}{{display:block}}</style>'
                     f'<div class="group" id="plot-{k}"><small>{note}</small>')
        for group,title in groups:
            views.append(f'<p style="margin:.8em 0 .1em"><strong>{title}</strong></p>')
            for arm,name,color in [('cold','不带入先验','#657788'),('ridge','核岭回归','#b4642e'),
                                    ('semantic','正交约束','#0b7665')]:
                v = study[group][arm][k if k=='transfer' else 'all_'+k]
                if not 0<=v<=limit:
                    raise ValueError((group,k,v))
                value = f'{v:.2%}' if limit==1 else f'{v:.2f} 条'
                views.append(f'<div class="bars"><span>{name}</span><div class="track">'
                             f'<div style="width:{100*v/limit:.4f}%;background:{color}"></div>'
                             f'</div><b>{value}</b></div>')
        views.append('</div>')
    return ''.join(nav+views+['<small>固定留出与轮换留出同时改变了措辞、学生和保护范围。'
                             '只在同一分组内比较方法。</small></section>'])


def curve() -> str:
    data = read('study')['means']
    svg = ['<figure style="margin:14px auto"><svg viewBox="0 0 670 290" width="100%" role="img" '
           'aria-label="固定留出组中复用学生每课反馈由二十七条降至十四条，晚入学组末段接近。">']
    for t in (10,15,20,25,30):
        y = 245-(t-10)*10
        svg.append(f'<path d="M55 {y}H621" stroke="#dde4e1"/>'
                   f'<text x="45" y="{y+5}" text-anchor="end" fill="currentColor">{t}</text>')
    for i in range(6):
        svg.append(f'<text x="{78+i*105}" y="276" text-anchor="middle" fill="currentColor">第 {i+1} 轮</text>')
    for arm,n,color,xpos in [('cold','不带入先验','#657788',62),('semantic','复用旧经验','#0b7665',253),
                             ('late','晚一轮入学','#b4642e',440)]:
        start = int(arm=='late')
        pts = [(i,data[arm][f'w{i}_paid']) for i in range(start,6)]
        line = ' '.join(f'{78+105*i},{245-(t-10)*10:.1f}' for i,t in pts)
        dashed = 'stroke-dasharray="5,4"' if start else ''
        svg.append(f'<text x="{xpos}" y="23" fill="{color}" font-weight="600">{n}</text>'
                   f'<polyline points="{line}" {dashed} stroke="{color}" stroke-width="2.7" fill="none"/>')
        for i,t in pts:
            x,y = 78+i*105,245-(t-10)*10
            svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}">'
                       f'<title>{n} · 第 {i+1} 轮 · {t:.2f} 条</title></circle>')
            if arm=='semantic':
                svg.append(f'<text x="{x}" y="{y+23 if i else y-9}" font-size="15" '
                           f'text-anchor="middle" fill="{color}">{t:.2f}</text>')
    svg.append('</svg><figcaption>纵轴为每课平均判词数，从 10 起。每轮八个新组合。'
               '晚入学者可以在第二轮起复用，悬停可查看数据。</figcaption></figure>')
    return ''.join(svg)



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
        name = 'lagoon_'+key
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
        name = 'lagoon_'+key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()
