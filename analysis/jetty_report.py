"""Build the E15 offline report with MathML, local appendices and matched controls."""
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
SOURCE = DOCS/'MQR-E15-online.md'
EXTRAS = ('plan','theory','pair_plan','code_plan','guard_plan','guard',
          'life_plan','life','retire_plan','retire','reproduce')


def chart() -> str:
    """Each panel uses a distinct intervention and denominator."""
    def read(name: str) -> dict:
        return json.loads((ROOT/f'analysis/results/jetty_{name}.json').read_text())

    curve = read('code')['summary']['joint']['curve']
    main = read('summary')['bench']['H64']
    pair = read('pair_summary')['panels']
    blocks = [
        ('success','零反馈迁移','每名学生自有一套随机词义。对相同八组未教搭配，先不付费，检查选择是否正确。',
         1,[(f'已学 {i} 对',v) for i,v in enumerate(curve['zero'])]),
        ('paid','新题实付','每个新搭配最多付八条。反向解释要多确认一次。对称停问时所有经验水平的均值相同。',
         8,[(f'已学 {i} 对',v) for i,v in enumerate(curve['paid'])]+[('条件对称',curve['balanced'][0])]),
        ('loop','主试验','陌生指令 H，64 封消息。图示首手行动正确率。即使选错程序，也可能作出相同行动。',
         1,[(name,main[k]['hit']) for k,name in [('live','正常回写'),('cut','同权切断'),
             ('direct','只训直接乘积'),('copy','原脉冲旁路'),('even','均匀写入'),('pure','纯响应投影')]]),
        ('pulse','第二次注入','交换两色后强制分数反向。比较同一陌生 H 长卷上的行动正确率。',
         1,[(name,pair[k]['H64']['hit']) for k,name in [('double','双次注入'),('sever','切断首次回写'),
              ('single','只用首次回写'),('simple','直接乘积'),('relay','只用第二次注入')]])]
    head = ['<section class="chart" aria-label="交互实验图"><h3>旧经验提高了判断，还是减少了付款？</h3>']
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
        name = 'jetty_'+suffix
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
        name = 'jetty_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
