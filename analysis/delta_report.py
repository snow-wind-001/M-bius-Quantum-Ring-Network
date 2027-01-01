"""Build the E20 offline report with MathML, local appendices and matched controls."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

if __package__:
    from .bridge_report import STYLE
else:
    from bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'docs'
SOURCE = DOCS/'MQR-E20-online.md'
FIRST = ('live','theory','retrieval','scale','loop','loop_budget','real','reproduce')
EXTRAS = FIRST+tuple(sorted(p.stem[6:] for p in (ROOT/'analysis').glob('delta_*.md')
                            if p.stem[6:] not in FIRST))


def progress(gain: dict) -> str:
    """Per-lesson net labels saved after charging the warm learner for all four old tasks."""
    rows = gain['curriculum']['reuse']['net']
    if len(rows)!=16 or any(abs(n)>100 for r in rows for n in r):
        raise ValueError('Net curve scale')
    ticks = ['<figure><svg viewBox="0 0 680 288" width="100%" role="img" '
             'aria-label="每个新任务结束时累计节省的反馈，负值表示尚未回本。第十项后均值首次为正">']
    for v in range(-100,101,50):
        y = 126-v
        color = '#738287' if v==0 else '#dde4e8'
        ticks.append(f'<path d="M50 {y}H665" stroke="{color}"/>'
                     f'<text x="42" y="{y+5}" text-anchor="end" fill="currentColor">{v}</text>')
    pts = [(60+39*i,126-m,126-l,126-h) for i,(m,l,h) in enumerate(rows)]
    area = [f'{x},{a}' for x,_,a,_ in pts]+[f'{x},{b}' for x,_,_,b in reversed(pts)]
    line = [f'{x},{y}' for x,y,_,_ in pts]
    ticks.append(f'<polygon points="{" ".join(area)}" fill="#9edacc" opacity=".45"/>'
                 f'<polyline points="{" ".join(line)}" fill="none" stroke="#146c62" stroke-width="3"/>')
    for i,(x,y,_,_) in enumerate(pts,1):
        m,l,h = rows[i-1]
        color = '#146c62' if m>0 else '#b0502b'
        ticks.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}">'
                     f'<title>第 {i} 课 · {m:.2f} [{l:.2f}, {h:.2f}]</title></circle>'
                     f'<text x="{x}" y="250" fill="currentColor" text-anchor="middle">{i}</text>')
    return ''.join(ticks)+('<text x="355" y="282" fill="currentColor" text-anchor="middle">'
                           '学完的新任务数</text></svg><figcaption>累计少问的反馈条数。阴影为按学生配对的逐点 95% 区间。'
                           '鼠标停在数据点上可查看数值。</figcaption></figure>')


def chart() -> str:
    """Display paid decisions and independent action scores, without pooling environments."""
    def read(name: str) -> dict:
        return json.loads((ROOT/f'analysis/results/delta_{name}.json').read_text())

    curve = read('trust')['summary']
    arms = [('cold_adaptive','冷启动，自适应'),('novel','逐词从头学'),('guard','严格准入'),
            ('focus','固定复用先验'),('adaptive','自适应复用')]
    blocks = []
    for key,label,domain,metric,limit,note in [
            ('success','持续复用','reuse','total',500,'16 项新课。除冷启动外，四项先修也计入总费用。条形越短越省。'),
            ('paid','半数复用','mixed','total',500,'8 项组合和 8 项无关任务。计入四项先修后，冷启动费用最低。'),
            ('fresh','全新排列','new','total',500,'后续 16 项为独立随机排列。所有老生都要支付先修费用。'),
            ('switch','中途失效','to_new','total',500,'先组合 8 项，再切换为 8 项全新排列。系统不知道切换时刻。'),
            ('recover','中途恢复','to_reuse','total',500,'先学 8 项独立排列，再回到 8 项旧技能组合。'),
            ('quality','行动命中','reuse','online',1,'持续复用环境下，16 项新课各抽 32 次无反馈行动。条形越长越好。')]:
        blocks.append((key,label,note,limit,
                       [(title,curve[domain]['mean'][arm][metric]) for arm,title in arms]))
    head = ['<section class="chart" aria-label="交互实验图"><h3>先修课什么时候值得付费？</h3>']
    body = []
    for key, name, note, limit, values in blocks:
        checked = 'checked' if key == 'success' else ''
        head.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                    f'<label for="tab-{key}">{name}</label>')
        body.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                    f'<div class="group" id="plot-{key}"><small>{note}</small>')
        for i, (title, v) in enumerate(values):
            if not 0 <= v <= limit:
                raise ValueError('Chart value outside range')
            color = ('#146c62', '#477c9d')[i % 2]
            label = f'{v:.2f} 条' if limit > 1 else f'{v:.2%}'
            body.append(f'<div class="bars"><span>{title}</span><div class="track">'
                        f'<div style="background:{color};width:{100*v/limit:.3f}%"></div>'
                        f'</div><b>{label}</b></div>')
        body.append('</div>')
    return ''.join(head+body+['</section>'])


def main() -> None:
    opts = ['pandoc', '-f', 'markdown+tex_math_single_backslash', '-t', 'html5',
            '--mathml', '--no-highlight']
    doc = subprocess.check_output(opts+['-s', '--toc', '--toc-depth=2', '-H',
                                        'state-readout/style.html', SOURCE.name], cwd=DOCS, text=True)
    doc = doc.replace('</head>', STYLE + '''
<style>
details p{overflow-wrap:anywhere}.bars{grid-template-columns:10em auto 5em}.bars b{white-space:nowrap}
@media(max-width:620px){
  math[display=inline]{display:inline-block;max-width:100%;overflow-x:auto;vertical-align:middle}
  .bars{grid-template-columns:8em auto 4.4em;gap:6px}
}
</style></head>''')
    if doc.count('<!--feedback-chart-->') != 1:
        raise RuntimeError('Missing chart marker')
    doc = doc.replace('<!--feedback-chart-->', chart())
    gain = json.loads((ROOT/'analysis/results/delta_gain.json').read_text())
    doc = doc.replace('<!--net-curve-->', progress(gain))
    parts = ['<h2 id="appendices">随页附录</h2><p>点击标题展开。论文以外的原始记录和程序位于仓库内。</p>']
    for suffix in EXTRAS:
        name = 'delta_'+suffix
        source = (ROOT/'analysis'/f'{name}.md').read_text()
        # Pandoc's MathML reader expects an explicit group for roman subscripts.
        source = re.sub(r'\{\\rm ([a-z0-9]+)\}', r'{\\mathrm{\1}}', source)
        title = source.splitlines()[0].lstrip('# ')
        part = subprocess.check_output(opts+['--id-prefix', name+'-'], input=source, text=True)
        part = re.sub(r'href="(?!https?:|#|mailto:|/)([^"]+)"',
                      lambda m: 'href="../analysis/'+m[1]+'"', part)
        parts.append(f'<details id="{name}"><summary>{escape(title)}</summary>{part}</details>')
    doc = doc.replace('</body>', '\n'.join(parts)+'''
<script>
function follow(){
 const el=document.getElementById(decodeURIComponent(location.hash.slice(1)))
 if(el && el.tagName==="DETAILS"){el.open=true;el.scrollIntoView()}
}
addEventListener("hashchange",follow)
follow()
</script></body>''')
    for suffix in EXTRAS:
        name = 'delta_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
