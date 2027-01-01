"""Build the E16 offline report with MathML, local appendices and matched controls."""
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
SOURCE = DOCS/'MQR-E16-online.md'
EXTRAS = ('live','plan','match_plan','match','repair_plan','theory','order_plan','phase_plan',
          'order','human_plan','human_protocol','human_transfer','human_later_plan','human','reproduce')


def chart() -> str:
    """Display paid decisions and independent action scores, without pooling environments."""
    def read(name: str) -> dict:
        return json.loads((ROOT/f'analysis/results/keel_{name}.json').read_text())

    summary = read('summary')['global']
    repair = read('repair')['summary']['interleaved']
    names = ['初始搭配','新搭配一','新搭配二','英文改写','中文改写','反转','持续反转','恢复']
    held = summary['active']['by_stage']['held']
    blocks = [
        ('success','旧经验迁移','全局反转环境。用同一批封存搭配，在初始及前三段结束时检查。考卷中的组合从未付费。',
         1,[(name,held[j][0]) for j,name in enumerate(['冷启动','学完初始搭配','学完新搭配一','学完新搭配二'])]),
        ('paid','每段实付','每段有 64 次决定。全局反转环境，均值含定期检查，重合只付一次。',
         64,list(zip(names,summary['active']['by_stage']['paid']))),
        ('play','在线行动','全局反转环境，每次在获得判词之前决定。原约定回来后也要重新确认。',
         1,list(zip(names,summary['active']['by_stage']['accuracy']))),
        ('fix','交错教学','独立复测，局部反转。八条指令交错到达，检查同一指令的间隔决定变化能否及时发现。',
         1,[(name,repair[k]['acc']) for k,name in [('old','原策略'),('early','只修扩容'),
             ('panel','只改核实'),('review','教学室版本'),('fixed','固定八手'),('prior','冻结语义')]])]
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
        name = 'keel_'+suffix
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
        name = 'keel_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
