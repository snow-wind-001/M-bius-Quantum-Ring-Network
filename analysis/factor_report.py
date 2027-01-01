"""Build the offline E8 report and its interactive paid-feedback comparisons."""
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
SOURCE = DOCS/'MQR-E8-online.md'
EXTRAS = ('plan', 'pair_plan', 'span_plan', 'theory', 'language',
          'native', 'loop_plan', 'loop', 'coach')


def chart() -> str:
    """Compare actual charges and attainment for five rounds of four lessons each."""
    summary = json.loads((ROOT/'analysis/results/factor_summary.json').read_text())['means']
    out = ['<section class="chart" aria-label="每轮实付与课前掌握">',
           '<h3>同样的四项基础技能，积累组合经验后每课能少问几条？</h3>',
           '<small>每轮 32 名学生各学 4 课。绿色表示持续学习，蓝色表示逐课重启。'
           '实付含每课 8 条验证，另有共同的 512 条基础教学。切换指标可看速度和课前掌握率。</small>']
    groups = []
    for key, title, maximum in [('paid', '实付反馈', 20), ('wait', '首次达标等待', 12),
                                ('start', '课前达标', 1), ('end', '终点正确率', 1)]:
        checked = 'checked' if key == 'paid' else ''
        out.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                   f'<label for="tab-{key}">{title}</label>')
        groups.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                      f'<div class="group" id="plot-{key}">')
        for i in range(5):
            for arm, name, color in [('factor', '持续', '#167968'), ('reset', '重启', '#466f96')]:
                value = summary[arm][f'round{i}_{key}']
                if not 0 <= value <= maximum:
                    raise ValueError('Metric outside chart limits')
                label = f'{value:.2f}' if maximum > 1 else f'{100*value:.2f}%'
                groups.append(f'<div class="bars"><span>第 {i+1} 轮 · {name}</span><div class="track">'
                              f'<div style="background:{color};width:{100*value/maximum:.3f}%"></div>'
                              f'</div><b>{label}</b></div>')
        unit = f'{maximum} 条' if maximum > 1 else '100%'
        groups.append(f'<small>当前刻度从 0 到 {unit}。各指标在自己的刻度内比较。</small></div>')
    return ''.join(out+groups+['<small>等待和终点使用标准问法。课前达标的等待记零，'
                                '最终未达标计 44 条。终点为类别平衡准确率。</small></section>'])


def main() -> None:
    opts = ['pandoc', '-f', 'markdown+tex_math_single_backslash', '-t', 'html5',
            '--mathml', '--no-highlight']
    doc = subprocess.check_output(opts+['-s', '--toc', '--toc-depth=2', '-H',
                                        'state-readout/style.html', SOURCE.name], cwd=DOCS, text=True)
    doc = doc.replace('</head>', STYLE + '''
<style>
details p{overflow-wrap:anywhere}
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
        name = 'factor_'+suffix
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
        name = 'factor_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
