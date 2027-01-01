"""Build the offline E6 report and its interactive paid-feedback comparisons."""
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
SOURCE = DOCS/'MQR-E6-online.md'
EXTRAS = ('plan', 'language', 'source', 'native', 'feedback', 'lifecycle_report', 'consolidate',
          'budget_plan', 'diverse_plan', 'live_plan', 'route_plan', 'request_plan', 'anchor_plan',
          'language_plan', 'source_plan', 'feedback_plan', 'lifecycle_plan', 'consolidate_plan',
          'consolidate_depth_plan', 'consolidate_lock')


def chart() -> str:
    """Same evaluation opportunities for all four comparisons, no pooled cohorts."""
    summary = json.loads((ROOT/'analysis/results/relay_diverse.json').read_text())['comparisons']['fixed']
    out = ['<section class="chart" aria-label="反馈分配与独立成绩">',
           '<h3>少付一次重复问法，哪些能力有变化？</h3>',
           '<small>6901–6932，32 个种子、每个两个方向。数字是两个新任务合计请求的标签。</small>']
    groups = []
    for key, title in [('new_heldout', '新题改写'), ('joint', '标准联合'),
                       ('robust', '严格联合'), ('pre', '在线动作')]:
        checked = 'checked' if key == 'new_heldout' else ''
        out.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                   f'<label for="tab-{key}">{title}</label>')
        groups.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                      f'<div class="group" id="plot-{key}">')
        for arm, name in [('fixed', '全收'), ('first_three', '前三窗'), ('novel', '去重'),
                          ('aligned_fixed', '对齐全收'), ('aligned_first_three', '对齐前三窗'),
                          ('aligned_novel', '对齐去重')]:
            val = 100*summary[arm][key]['mean']
            n = int(summary[arm]['new']['mean'])
            groups.append(f'<div class="bars"><span>{name} · {n}</span><div class="track">'
                          f'<div style="width:{val:.3f}%"></div></div><b>{val:.1f}%</b></div>')
        groups.append('</div>')
    return ''.join(out+groups+['<small>联合通过率按整条方向流统计。对齐前三窗为事后补充对照。</small></section>'])


def main() -> None:
    opts = ['pandoc', '-f', 'markdown+tex_math_single_backslash', '-t', 'html5',
            '--mathml', '--no-highlight']
    doc = subprocess.check_output(opts+['-s', '--toc', '--toc-depth=2', '-H',
                                        'state-readout/style.html', SOURCE.name], cwd=DOCS, text=True)
    doc = doc.replace('</head>', STYLE + '</head>')
    if doc.count('<!--feedback-chart-->') != 1:
        raise RuntimeError('Missing chart marker')
    doc = doc.replace('<!--feedback-chart-->', chart())
    parts = ['<h2 id="appendices">随页附录</h2><p>点击标题展开。论文以外的原始记录和程序位于仓库内。</p>']
    for suffix in EXTRAS:
        name = 'relay_'+suffix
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
        name = 'relay_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
