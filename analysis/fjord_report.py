"""Build an offline, accessible E22 report with embedded experimental comparisons."""
from pathlib import Path
import json
import subprocess
from html import escape
import re

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E22-online.md'
FIRST = ('live','theory','scale','engine','loop','reproduce')
MORE = FIRST+tuple(sorted(p.stem[6:] for p in (ROOT/'analysis').glob('fjord_*.md')
                         if p.stem[6:] not in FIRST))


def read(name: str) -> dict:
    return json.loads((ROOT/'analysis/results'/f'fjord_{name}.json').read_text())


def comparison() -> str:
    data = read('confirm')['summary']['mean']
    labels = [('reuse','旧技能组合'),('exception','单点例外'),('perm','独立置换'),('iid','逐行随机')]
    fields = [('paid','每课反馈',32,'条形越短，使用的教学反馈越少。'),
              ('online','无反馈行动',1,'每课 32 个外部随机行动。条形越长越准。'),
              ('n80','首次达标',33,'每条反馈后检查独立卷，未达标记为 33。'),
              ('end','末考准确率',1,'每课 32 个棋局历史 × 8 个起点，评测不回流。')]
    nav = ['<section class="chart"><h3>哪些新课用到了先修知识？</h3>']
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
    saved = read('verify')
    svg = ['<figure style="margin:14px auto"><svg viewBox="0 0 690 305" width="100%" role="img" '
           'aria-label="先修成本在连续课程末段收回，交错课程的区间仍跨零。">']
    for y in (-200,-150,-100,-50,0,50):
        h = 76-.86*y
        svg.append(f'<path d="M62 {h}H660" stroke="{("#879891" if y==0 else "#dfe6e5")}"/>'
                   f'<text x="53" y="{h+4}" text-anchor="end" fill="currentColor">{y}</text>')
    for i in range(5):
        label = '先修后' if not i else f'第 {i} 段'
        svg.append(f'<text x="{96+125*i}" y="292" fill="currentColor" text-anchor="middle">{label}</text>')
    for key,title,color,shift in [('continuous','连续课 · 96 人','#117364',-6),
                                  ('interrupted','交错课 · 32 人','#af5126',6)]:
        series = saved[key]
        path = ' '.join(f'{96+125*i+shift},{76-.86*m}' for i,(m,l,h) in enumerate(series))
        left = 80 if shift<0 else 262
        svg.append(f'<text x="{left}" y="22" fill="{color}" font-size="17" font-weight="600">{title}</text>'
                   f'<polyline points="{path}" stroke-width="2.8" fill="none" stroke="{color}"/>')
        for i,(m,l,h) in enumerate(series):
            x,y,a,b = 96+125*i+shift,76-.86*m,76-.86*l,76-.86*h
            svg.append(f'<g><title>{title} · {m:.2f} [{l:.2f}, {h:.2f}]</title>'
                       f'<path d="M{x-6} {a}h12 M{x} {a}V{b} M{x-6} {b}h12" stroke="{color}" stroke-width="2"/>'
                       f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/></g>')
            if i==4:
                svg.append(f'<text x="614" y="{y+4}" font-size="17" fill="{color}">{m:+.2f}</text>')
    return ''.join(svg)+('</svg><figcaption>累计节省的反馈条数等于同批冷启动减去有先修的费用，'
                          '包含无规律任务。竖线为逐段 95% 配对区间。两批种子不同，曲线间距不能直接解释为中断的因果效应。</figcaption></figure>')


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
        name = 'fjord_'+key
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
        name = 'fjord_'+key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()
