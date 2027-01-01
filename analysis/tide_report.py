"""Build the E12 offline report with MathML, local appendices and matched controls."""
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
SOURCE = DOCS/'MQR-E12-online.md'
EXTRAS = ('plan', 'theory', 'challenge', 'pen', 'language', 'retrieve', 'exclude',
          'checkpoint', 'qr', 'coach')


def chart() -> str:
    data = json.loads((ROOT/'analysis/results/tide_summary.json').read_text())
    labels = [('independent', '逐题重置位置'), ('active', '跨题追踪位置'),
              ('filter', '追踪加随机抽样'), ('recent', '只用最近经验'),
              ('flat_active', '均匀候选加选样'), ('reset', '均匀候选加随机'), ('static', '固定旧映射')]
    def series(metric: str, group: str = 'total') -> list:
        return [(name, data['totals'][key][group][metric]) for key, name in labels]
    blocks = [
        ('success', '全程合格', '每组 32 名学生，共 2,048 题。正式发布且 T、P 独立卷二选一均达到 90%。',
         1, series('qualified')),
        ('paid', '每题实付', '包括未达标题和 8 条固定监测。上限 24 条，最低 10 条。',
         24, series('paid')),
        ('switch', '切换首题', '五次未预告的规则变化，每组 160 题。首题合格率对过早相信旧规则很敏感。',
         1, series('qualified', 'switch')),
        ('transfer', '陌生组合', '固定 512 个学生与题目配对，分叉独立教学。最后一项仅清除位置经验。',
         1, [(name, data['probes'][key]['qualified']) for key, name in
             [('pre','适应前'),('eight','经历 8 题'),('post','经历 16 题'),('post_without','16 题后去经验')]])]
    head = ['<section class="chart" aria-label="交互实验图"><h3>跨题经验何时有用？</h3>']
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
        name = 'tide_'+suffix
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
        name = 'tide_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
