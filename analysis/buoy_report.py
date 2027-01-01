"""Build the E14 offline report with MathML, local appendices and matched controls."""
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
SOURCE = DOCS/'MQR-E14-online.md'
EXTRAS = ('plan','theory','audit','guard','cycle_plan','role_plan','curve_plan',
          'delay_plan','delay_jitter_plan','delay','natural_plan','natural_followup',
          'natural_direction','natural','coach')


def chart() -> str:
    """Show speed, actual fees, maintenance, and online action with separate denominators."""
    def read(name: str) -> dict:
        return json.loads((ROOT/f'analysis/results/buoy_{name}.json').read_text())['totals']

    main, life, curve = read('summary'), read('life'), read('curve')
    marks = [('0','未开始'),('8','第 8 窗后'),('16','第 16 窗后'),('24','第 24 窗后'),
             ('32','第 32 窗后'),('72','第 72 窗后'),('96','第 96 窗后'),('words','仅词面经验')]
    gates = [('grow_write','动态竞争'),('rapid_write','允许提前复用'),('four_write','独立学四条'),
             ('eight_write','独立学八条'),('shared_write','共享 96 条'),('grow_product','动态加乘积')]
    blocks = [
        ('success','正式主检验','同一学生最后同时掌握四种措辞的比例。每段路由至少 80%，32 名学生，主试验全程每人 96 条。',
         1,[(v,main[k]['all_pass']/32) for k,v in [('full','历史度量和保护'),('isotropic','普通投影保护'),
             ('free','度量无保护'),('both_off','两者都不用'),('linear','去掉乘积'),('random','随机反馈行')]]),
        ('paid','新题实付','补充的单项排除试验。相同新措辞 E 和 F 分别独立教学，均值包含监测，每种最多 8 条。',
         8,[(name,curve[k]['paid']) for k,name in marks]),
        ('direct','零反馈迁移','同一批新题在尚未购买新判词时的路由正确率。补充试验的词面先验强于正式试验。',
         1,[(name,curve[k]['zero']) for k,name in marks]),
        ('switch','结构竞争','六种措辞各返回一次，终点评估六项同时达到 80% 的人数比例。此处的竞争对象是读出。',
         1,[(name,life[k]['pass']) for k,name in gates])]
    head = ['<section class="chart" aria-label="交互实验图"><h3>旧经验在哪一步有帮助？</h3>']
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
        name = 'buoy_'+suffix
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
        name = 'buoy_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
