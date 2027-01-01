"""Build the offline E9 report and its interactive paid-feedback comparisons."""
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
SOURCE = DOCS/'MQR-E9-online.md'
EXTRAS = ('plan', 'switch_plan', 'arena', 'theory', 'language', 'native',
          'retention', 'alias', 'coach')


def chart() -> str:
    """Do not mix fixed-budget accuracy and adaptive-cost contrasts."""
    summary = json.loads((ROOT/'analysis/results/weave_summary.json').read_text())['means']
    switch = json.loads((ROOT/'analysis/results/weave_switch.json').read_text())['means']
    out = ['<section class="chart" aria-label="分阶段学习速度和复核成本">',
           '<h3>旧经验何时有帮助，什么时候会误导？</h3>',
           '<small>第一次实验比较相同的 8 条反馈，以及允许自主请求后的合格率。'
           '追加实验使用另一批 32 名学生，每次比较均在同一批学生内完成。</small>']
    groups = []
    first = [('early','1–8'), ('middle','9–16'), ('late','17–24'), ('shift','换组后')]
    second = [('first','初学 A'),('new','初学 B'),('return_A','再遇 A'),('return_B','再遇 B')]
    panels = [
        ('eight','固定 8 条','after_two',summary,first,[('fixed','正边'),('identity','单位阵'),('moment','二阶矩')],
         '主试验，8 条反馈后的过程准确率。最后一段更换了隐藏配对。'),
        ('release','主动学习合格率','qualified',summary,first,
         [('active','主动'),('active_plain','单位阵'),('watch','重置')],
         '主试验，正式登记并在独立 T/P 终点均至少 90% 的比例。'),
        ('paid','追加实付','paid',switch,second,[('banks','多表'),('cover','覆盖'),('discard','重置')],
         '追加实验，每课实付条数。横轴为 0–32。多表在旧关系回归时可以唤醒历史更新统计。'),
        ('end','追加合格率','qualified',switch,second,[('banks','多表'),('cover','覆盖'),('discard','重置')],
         '追加实验，合格发布按整节课判定，所有失败均在分母中。')]
    for key, title, metric, data, phases, arms, caption in panels:
        checked = 'checked' if key == 'eight' else ''
        out.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                   f'<label for="tab-{key}">{title}</label>')
        groups.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                      f'<div class="group" id="plot-{key}"><small>{caption}</small>')
        maximum = 32 if key == 'paid' else 1
        for phase, label in phases:
            for (arm, name), color in zip(arms,['#167968','#466f96','#ae6322']):
                value = data[arm][phase][metric]
                if not 0 <= value <= maximum:
                    raise ValueError('Outside chart limits')
                text = f'{value:.2f}' if maximum > 1 else f'{100*value:.2f}%'
                groups.append(f'<div class="bars"><span>{label} · {name}</span><div class="track">'
                              f'<div style="background:{color};width:{100*value/maximum:.3f}%"></div>'
                              f'</div><b>{text}</b></div>')
        groups.append('</div>')
    return ''.join(out+groups+['</section>'])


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
        name = 'weave_'+suffix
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
        name = 'weave_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
