"""Build the E19 offline report with MathML, local appendices and matched controls."""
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
SOURCE = DOCS/'MQR-E19-online.md'
FIRST = ('live','theory','matched','go','loop','edit','retire','human','reproduce')
EXTRAS = FIRST+tuple(sorted(p.stem[6:] for p in (ROOT/'analysis').glob('shore_*.md')
                            if p.stem[6:] not in FIRST))


def chart() -> str:
    """Display paid decisions and independent action scores, without pooling environments."""
    def read(name: str) -> dict:
        return json.loads((ROOT/f'analysis/results/shore_{name}.json').read_text())

    curve = read('summary')
    blocks = []
    for key,label,domain,metric,limit,note in [
            ('success','新课支出','compose','paid',260,'相同的四个组合任务。只统计新课中每位学生平均交付的判词数。'),
            ('paid','计入旧课','compose','total',400,'把前面学过的旧课计入同一张账单。四个新词还不够收回旧课成本。'),
            ('quality','行动命中','compose','online',1,'同一批学生的 512 次新课行动。未买判词的回合也计入。'),
            ('threshold','首次达标','compose','n80',120,'在独立判断中首次达到 80% 的反馈数。各组 32 人全部达标。'),
            ('exception','单点例外','exception','paid',260,'每个组合任意修改一个位置。只统计新课费用。'),
            ('fresh','独立规则','fresh','paid',260,'四个新词都重新独立抽取。只统计新课费用。')]:
        vals = [curve[domain]['mean'][f'compose_{i}'][metric] for i in range(5)]
        blocks.append((key,label,note,limit,[(f'学过 {i} 个旧词',v) for i,v in enumerate(vals)]))
    head = ['<section class="chart" aria-label="交互实验图"><h3>经验积累后，学生在哪里少问了？</h3>']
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
    parts = ['<h2 id="appendices">随页附录</h2><p>点击标题展开。论文以外的原始记录和程序位于仓库内。</p>']
    for suffix in EXTRAS:
        name = 'shore_'+suffix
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
        name = 'shore_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
