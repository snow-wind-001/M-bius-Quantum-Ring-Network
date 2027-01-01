"""Build the E18 offline report with MathML, local appendices and matched controls."""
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
SOURCE = DOCS/'MQR-E18-online.md'
EXTRAS = ('live','theory','probe','novel','curve','rank','go','human','reproduce',
          'plan','route_plan','wake_plan','confirm_plan','loop_plan','reword_plan','intent_plan','lora_plan','repair_plan',
          'transfer_plan','probe_plan','probe_matched_plan','novel_plan','theory_plan',
          'theory_transfer_plan','go_plan','go_extra_plan','go_replication_plan',
          'human_plan','human_match_plan','human_later_plan')


def chart() -> str:
    """Display paid decisions and independent action scores, without pooling environments."""
    def read(name: str) -> dict:
        return json.loads((ROOT/f'analysis/results/sound_{name}.json').read_text())

    curve = read('curve')
    blocks = []
    for key,label,domain,metric,limit,note in [
            ('success','新任务','plain_affine','new',400,'相同的四个新词。各组都先学过地址。只统计新课中的人均提问。'),
            ('paid','计入旧课','plain_affine','total',720,'累计到同一个终点。先学地址、旧词，再学四个新词。'),
            ('quality','行动命中','plain_affine','action',1,'同一批学生。四个陌生词共 512 次行动，完整计入未购买的判断。'),
            ('break','规则突变','plain_break','new',400,'前四词遵循规律，后四词各自独立。只统计新课。'),
            ('hard','隐含数量','pressure_affine','new',400,'旧规律仍有效。用自然语言间接描述数量，保留 Qwen 的误读。')]:
        vals = curve[domain][metric]['mean']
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
        name = 'sound_'+suffix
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
        name = 'sound_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
