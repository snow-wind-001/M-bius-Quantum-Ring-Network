"""Build an offline, accessible E21 report with embedded experimental comparisons."""
from pathlib import Path
import json
import subprocess
from html import escape
import re

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E21-online.md'
FIRST = ('live','theory','engine','retention','scale','loop','real','reproduce')
MORE = FIRST+tuple(sorted(p.stem[8:] for p in (ROOT/'analysis').glob('estuary_*.md')
                         if p.stem[8:] not in FIRST))


def read(name: str) -> dict:
    return json.loads((ROOT/'analysis/results'/f'estuary_{name}.json').read_text())


def comparison() -> str:
    data = read('confirm')['summary']['mean']
    labels = [('reuse','旧技能组合'),('exception','单点例外'),('perm','独立置换'),('iid','逐行随机')]
    fields = [('paid','每课反馈',32,'条形越短，使用的教学反馈越少。'),
              ('online','无反馈行动',1,'每课 32 个外部随机行动。条形越长越准。'),
              ('n80','首次达标',33,'每条反馈后检查独立卷，未达标记为 33。'),
              ('end','末考准确率',1,'每课 32 个棋局历史 × 8 个起点，评测不回流。')]
    nav = ['<section class="chart"><h3>同样的起点与菜单生成方式，哪些任务受益？</h3>']
    graphs = []
    for i,(key,title,limit,note) in enumerate(fields):
        selected = 'checked' if i==0 else ''
        nav.append(f'<input type="radio" name="metric" id="tab-{key}" {selected}>'
                   f'<label for="tab-{key}">{title}</label>')
        graphs.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                      f'<div class="group" id="plot-{key}"><small>{note}</small>')
        for role,desc in labels:
            for arm,label,color in [('cold','冷启动','#487b9a'),('joint','有先修','#117364')]:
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
    rows = read('replay')['net']
    if len(rows)!=5:
        raise ValueError('Missing stages')
    blocks = ['<figure><svg viewBox="0 0 680 288" width="100%" role="img" '
              'aria-label="计入先修后累计节省的判词数。前三段尚有净支出，第四段结束后平均节约四十条。">']
    for y in (-200,-100,0,50):
        t = 55-.8*y
        line = '#7d928d' if y==0 else '#ddd'
        blocks.append(f'<path d="M56 {t}H665" stroke="{line}"/><text x="46" y="{t+5}"'
                      f' text-anchor="end" fill="currentColor">{y}</text>')
    path = ' '.join(f'{96+133*i},{55-.8*m}' for i,(m,_,_) in enumerate(rows))
    blocks.append(f'<polyline points="{path}" stroke-width="3" stroke="#0d7161" fill="none"/>')
    for i,(m,l,h) in enumerate(rows):
        x,y,lower,upper = 96+133*i,55-.8*m,55-.8*l,55-.8*h
        color = '#107264' if m>0 else '#a34d24'
        name = '仅先修' if not i else f'第 {i} 段后'
        blocks.append(f'<g><title>{name} · {m:.2f} [{l:.2f}, {h:.2f}]</title>'
                      f'<path d="M{x-7} {lower}h14 M{x} {lower}V{upper} M{x-7} {upper}h14" stroke="{color}" stroke-width="2"/>'
                      f'<circle cx="{x}" cy="{y}" r="4.5" fill="{color}"/>'
                      f'<text x="{x}" y="{lower+20}" text-anchor="middle" fill="{color}">{m:+.2f}</text>'
                      f'<text x="{x}" y="278" text-anchor="middle" fill="currentColor">{name}</text></g>')
    return ''.join(blocks)+('</svg><figcaption>累计净节约为冷启动费用减去有先修学生的费用，'
                             '包括无规律题。竖线为学生配对的逐段 95% 区间。</figcaption></figure>')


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
        name = 'estuary_'+key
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
        name = 'estuary_'+key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()
