"""Build the E11 offline report with MathML, local appendices and matched controls."""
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
SOURCE = DOCS/'MQR-E11-online.md'
EXTRAS = ('plan', 'arena', 'theory', 'state', 'language', 'native', 'render', 'checkpoint',
          'protection', 'shift', 'alarm', 'loop_plan', 'loop', 'fold', 'coach')


def chart() -> str:
    def read(name: str) -> dict:
        return json.loads((ROOT/f'analysis/results/stride_{name}.json').read_text())
    m = read('summary')
    cross = read('loop')['summary']
    shift = read('alarm')['summary']
    curves = m['curves']
    def stages(metric: str) -> list:
        return [(f'{8*j} 课 · {tag}', curves[arm][j][metric])
                for j in range(5) for arm, tag in [('factor', '共同原子'), ('ablated', '去先验')]]
    blocks = [
        ('success', '终点合格', '相同八道陌生题。已发布且 T/P 二选一均达 90%。每个经验阶段有 256 个配对结果。', 1,
         stages('qualified')),
        ('paid', '实付反馈', '每道封存题的教学与监测费用，所有未达标题也计入。上限 24 条，最低 10 条。', 24,
         stages('paid')),
        ('shift', '规则变化', '同一快照进入最后八题，比较继续依赖旧字典与遇到跨题冲突后撤回先验的合格率。', 1,
         [(f'{label} · {tag}', shift[s]['all'][arm]['qualified'][0])
          for s, label in [('stable','稳定'), ('full','全变'), ('partial','半数变化')]
          for arm, tag in [('qwen','沿用'), ('alarm','检测')]]),
        ('loop', '回写干预', '另 8 名学生、18 种留出问句的判断正确率。所有策略都使用已有判断。', 1,
         [(tag, cross[k]['held']['accuracy']) for k, tag in
          [('live','真实回写'),('cut','切断回写'), ('local','本地映射'),('mux','显式选择'),
           ('bag', '词袋路由'), ('swap', '错位指令')]])]
    head = ['<section class="chart" aria-label="交互实验图"><h3>同一个学生，旧经验怎样影响下一题？</h3>']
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
        name = 'stride_'+suffix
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
        name = 'stride_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
