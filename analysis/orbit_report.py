"""Build the E10 offline report with MathML, local appendices and matched controls."""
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
SOURCE = DOCS/'MQR-E10-online.md'
EXTRAS = ('plan', 'arena', 'theory', 'state', 'language', 'feedback', 'loop_plan', 'query_plan',
          'consolidate', 'coach')


def chart() -> str:
    def read(name: str) -> dict:
        return json.loads((ROOT/f'analysis/results/orbit_{name}.json').read_text())
    m = read('summary')['means']
    q = read('query_check')['summary']
    c = [read(f'consolidate_{i}')['gate']['average_new'] for i in range(64001,64004)]
    menu = [('locked', '仅保留 A'), ('grow', '动态'), ('fixed', '固定三环'),
            ('compact', '紧凑'), ('plain', '单位阵'), ('active', '主动')]
    blocks = [
        ('history','额外历史','需要 B/C 的 416 课。登记且独立 T、P 均达到 90% 才合格。',1,
         [(title, m[k]['extra']['qualified']) for k, title in menu]),
        ('paid','实付反馈','每名学生的平均新增费用。包含随机反例、拒绝与复核，最大 512 条。',512,
         [(title, m[k]['flow']['paid']) for k, title in menu]),
        ('semantic','未见指令','提前发问，已付技能分解器的三类未见表述。每类六个含义。',1,
         [(title+' · '+tag, q[k][g]['accuracy']) for g, title in
          [('near','近改写'), ('far','数字区间'), ('new','新措辞')]
          for k, tag in [('cue_split','联合'), ('bag_split','词袋')]]),
        ('off','完全关环','独立巩固试验，每名学生四种问法的新题平均词表正确率。',1,
         [(str(i+1)+' 号 · '+label, row[k]) for i, row in enumerate(c)
          for k, label in [('hard','硬监督'), ('distill_kl','蒸馏保持')]])]
    head = ['<section class="chart" aria-label="在线教学与独立试验"><h3>不同问题要看哪项指标？</h3>']
    body = []
    for key, name, note, limit, values in blocks:
        checked = 'checked' if key == 'history' else ''
        head.append(f'<input type="radio" name="metric" id="tab-{key}" {checked}>'
                    f'<label for="tab-{key}">{name}</label>')
        body.append(f'<style>#tab-{key}:checked ~ #plot-{key}{{display:block}}</style>'
                    f'<div class="group" id="plot-{key}"><small>{note}</small>')
        for i, (title, v) in enumerate(values):
            if not 0 <= v <= limit:
                raise ValueError('Chart value outside range')
            color = ('#146c62', '#477c9d')[i % 2]
            label = f'{v:.0f} 条' if limit > 1 else f'{v:.2%}'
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
        name = 'orbit_'+suffix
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
        name = 'orbit_'+suffix
        doc = doc.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__ == '__main__':
    main()
