"""Build the E13 offline report with MathML, local appendices and matched controls."""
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
SOURCE = DOCS/'MQR-E13-online.md'
EXTRAS = ('plan', 'theory', 'rank_plan', 'cover_plan', 'unanimous_plan', 'unanimous',
          'language_plan', 'language', 'language_select_plan', 'language_select',
          'natural', 'checkpoint', 'coach')


def chart() -> str:
    """Plot study and post-hoc checks separately using the recorded denominators."""
    folder = ROOT/'analysis/results'
    data = json.loads((folder/'harbor_summary.json').read_text())['summary']
    probes = json.loads((folder/'harbor_transfer.json').read_text())['report']
    names = [('early_reset', '正式 · 每题重置'), ('early', '正式 · 跨题保留'),
             ('early_reset_quarter', '转向 · 每题重置'), ('early_quarter', '转向 · 跨题保留'),
             ('probe_quarter', '转向 · 随机监测'), ('inspect_quarter', '转向 · 定向满额')]
    costs = [('reset', '重置两项'), ('place', '只保留位置'), ('law', '只保留规律'),
             ('joint', '两项同时保留'), ('probe', '混合先验随机监测'),
             ('inspect', '定向满额监测'), ('early_reset', '定向早停重置'),
             ('early', '定向早停保留')]

    def series(metric: str, group: str = 'total') -> list:
        items = costs if metric == 'paid' else names
        return [(name, data[key+'/'+group]['mean'][metric]) for key, name in items]

    blocks = [
        ('success', '全程合格', '每组 32 名学生，共 2,048 题。合格要求获准发布且两种问法各达到 90%。转向是事后重演。',
         1, series('qualified')),
        ('paid', '每题实付', '正式实验的教学与监测之和，计入未达标题。上限 24 条。坐标切换没有增加付费。',
         24, series('paid')),
        ('switch', '切换首题', '七次未预告变化，共 224 题。切换后的第一题更易受到旧经验误导。',
         1, series('qualified', 'switch')),
        ('transfer', '陌生组合', '固定 90° 新坐标的补充对照。每种规律 256 题，同一陌生题分别从教学前后独立分叉。',
         1, [(name, probes[key]['mean']['qualified']) for key, name in
             [('major_pre_full', '多数 · 适应前'), ('major_post_full', '多数 · 适应后'),
              ('exact_pre_full', '恰二 · 适应前'), ('exact_post_full', '恰二 · 适应后')]])]
    head = ['<section class="chart" aria-label="交互实验图"><h3>旧经验节省了什么？</h3>']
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
        name = 'harbor_'+suffix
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
        name = 'harbor_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
