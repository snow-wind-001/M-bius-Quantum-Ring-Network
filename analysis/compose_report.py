"""Build the offline E7 report and its interactive paid-feedback comparisons."""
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
SOURCE = DOCS/'MQR-E7-online.md'
EXTRAS = ('plan', 'portable_plan', 'reserve_plan', 'alias_plan',
          'limits', 'arena', 'language', 'native')


def chart() -> str:
    """Report label counts or success rates for five paired policies."""
    summary = json.loads((ROOT/'analysis/results/compose_summary.json').read_text())['reserve']['means']
    out = ['<section class="chart" aria-label="冲突后复核与费用">',
           '<h3>哪种策略能以较少反馈保持所学能力？</h3>',
           '<small>7701–7732，同一批 32 个种子。总反馈包含基础教学、组合主问和追问。'
           '主问只统计 12 项组合任务。条形长度按各项可能最大值缩放。</small>']
    groups = []
    for key, title, maximum in [('total', '总反馈', 2048), ('primary', '组合主问', 768),
                                ('held', '全程保持', 1), ('end', '标准问法', 1),
                                ('fresh', '陌生问法', 1)]:
        checked = 'checked' if key == 'total' else ''
        out.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                   f'<label for="tab-{key}">{title}</label>')
        groups.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                      f'<div class="group" id="plot-{key}">')
        for arm, name in [('reserve', '经验抵扣并补问'), ('active', '仅经验抵扣'),
                          ('local', '不抵扣'), ('discount', '低预算并补问'),
                          ('full', '全部请求')]:
            value = summary[arm][key]
            label = f'{value:.1f}' if maximum > 1 else f'{100*value:.2f}%'
            groups.append(f'<div class="bars"><span>{name}</span><div class="track">'
                          f'<div style="width:{100*value/maximum:.3f}%"></div></div><b>{label}</b></div>')
        groups.append('</div>')
    return ''.join(out+groups+['<small>保持率按整名学生统计。两类问法按任务平均平衡准确率统计。'
                                '结果相同只描述已观测样本。</small></section>'])


def main() -> None:
    opts = ['pandoc', '-f', 'markdown+tex_math_single_backslash', '-t', 'html5',
            '--mathml', '--no-highlight']
    doc = subprocess.check_output(opts+['-s', '--toc', '--toc-depth=2', '-H',
                                        'state-readout/style.html', SOURCE.name], cwd=DOCS, text=True)
    doc = doc.replace('</head>', STYLE + '''
<style>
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
        name = 'compose_'+suffix
        source = (ROOT/'analysis'/f'{name}.md').read_text()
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
        name = 'compose_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
