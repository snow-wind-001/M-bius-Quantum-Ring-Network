"""Build the E17 offline report with MathML, local appendices and matched controls."""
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
SOURCE = DOCS/'MQR-E17-online.md'
EXTRAS = ('live','plan','theory','calibration_plan','guard_plan','scope_plan','go_plan',
          'go_extra_plan','go','human_plan','human_angle_plan','human','reproduce')


def chart() -> str:
    """Display paid decisions and independent action scores, without pooling environments."""
    def read(name: str) -> dict:
        return json.loads((ROOT/f'analysis/results/sail_{name}.json').read_text())

    data = read('summary')
    first = data['calibration']['probes']['reuse']['stages']
    compare = data['guard']['change']
    loop = data['loop']
    labels = [('reuse','直接复用'),('check','至少查一次'),('wake','可唤醒首版'),
              ('guard','四题核实'),('independent','独立重学'),('full','完整纠错')]
    blocks = [
        ('success','同一批新题','64 个模拟学生。每学两组旧搭配，单独重做相同八组新题。条数只计这些新题的反馈。',
         7,[(f'已学 {2*i} 组',v[0]) for i,v in enumerate(first)]),
        ('paid','改约费用','128 个模拟学生。中途改约后又恢复，统计全部 48 个组合，每题平均反馈含失败。',
         7,[(label,compare[k]['mean'][0]) for k,label in labels]),
        ('play','改约正确率','同一批 128 人，同一条流。地址和方向同时识别正确才计入。',
         1,[(label,compare[k]['mean'][1]) for k,label in labels]),
        ('fix','Qwen 回写','另有 32 条真实 Qwen 训练流。64 封信下，陌生 H 指令的行动命中。',
         1,[(label,loop[k]['avg']['H'] if k!='cut' else loop['cut']['H'])
            for k,label in [('skill','技能预条件'),('plain','普通 Adam'),('cut','同权切断'),
                            ('direct','重训直接读出'),('even','均匀写入')]])]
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
        name = 'sail_'+suffix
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
        name = 'sail_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
