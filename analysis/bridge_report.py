"""Build a local reading edition with embedded proof sections and hit curves."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
SOURCE = DOCS / 'MQR-Qwen3-roadmap.md'
SUPPLEMENTS = (
    'bridge_feedback_math', 'bridge_fixed_class', 'bridge_capacity_audit',
    'bridge_math_contract', 'bridge_math_geometry', 'bridge_math_transfer',
    'bridge_transfer_audit', 'bridge_plan', 'bridge_delay', 'bridge_shadow_report',
    'bridge_shadow_plan', 'bridge_qwen', 'bridge_qwen_lora', 'bridge_qwen_lora_plan',
)
ARMS = [('related', '两项相关'), ('one', '一项相关'), ('fresh', '冷启动'),
        ('other', '另一方向'), ('random', '随机方向'), ('symbolic', '显式行列与题号')]
STYLE = """
<style>
html{scroll-padding-top:22px}
nav ul{columns:1}nav ul li{break-inside:avoid}nav ul>li>ul{margin-top:4px;padding-left:18px}
nav#TOC>ul{columns:2}nav#TOC{border-radius:10px}
nav#TOC a{text-decoration:none}nav#TOC a:hover{text-decoration:underline}
h1{font-size:clamp(24px,3.1vw,38px)}
h2, h3{break-after:avoid} colgroup col{width:auto!important}
a,code{overflow-wrap:anywhere}
pre{white-space:pre-wrap} table{display:block;overflow-x:auto}
table td, table th{min-width:74px;overflow-wrap:normal}
table th:first-child{min-width:136px} table th{font-weight:550}
details{background:white;border:1px solid var(--line);padding:11px 18px;margin:12px 0;border-radius:6px}
summary{font-weight:600;color:var(--teal);cursor:pointer}details h1{font-size:22px;margin-top:1em}
details math[display=block],math[display=block]{display:block;max-width:100%;overflow:auto}
.chart{background:#eef5f5;padding:18px 24px;margin:18px 0;border-radius:10px}
.chart h3{margin:0 0 6px}.chart small{display:block;line-height:1.5;font-size:14px}
.chart input{position:absolute;opacity:0}.chart label{border:1px solid #77959c;padding:6px 12px;
display:inline-block;margin:12px 6px 10px 0;line-height:1.4;border-radius:6px;cursor:pointer}
.chart input:checked+label{background:var(--ink);color:white}
.chart input:focus-visible+label{outline:2px solid #d07b00}
.group{display:none}.bars{display:grid;grid-template-columns:9em auto 4em;align-items:center;gap:12px;
font-size:15px;margin:9px 0;line-height:1.45;font-variant-numeric:tabular-nums}
.track{height:14px;background:#dae5e7;overflow:hidden;border-radius:3px}
.track div{height:100%;background:#167968}.bars:nth-child(n+4) .track div{background:#466f96}
.bars b{text-align:right;color:var(--ink)}
@media(max-width:750px){nav#TOC>ul{columns:1}.chart{padding:14px 12px}.chart label{padding:6px}
.bars{grid-template-columns:6.8em auto 3.3em;gap:6px;font-size:13px} details{padding:8px}}
@media print{.chart{break-inside:avoid}nav{display:none}summary{break-after:avoid}}
</style>"""


def chart() -> str:
    raw = json.loads((ROOT/'analysis/results/bridge_online.json').read_text())['arms']
    out = ['<section class="chart" aria-label="反馈与首新任务达标">',
           '<h3>不同反馈预算下有多少学生达到 80%</h3>',
           '<small>选择新反馈数查看累计达标的方向流。每组 32 个种子，每种子两个方向。</small>']
    groups = []
    for i, n in enumerate(range(0, 65, 16)):
        checked = 'checked' if n == 16 else ''
        out.append(f'<input type="radio" name="budget" id="budget-{n}" {checked}>'
                   f'<label for="budget-{n}">{n} 条</label>')
        groups.append(f'<style>#budget-{n}:checked ~ #bars-{n}{{display:block}}</style>'
                      f'<div class="group" id="bars-{n}">')
        for arm, label in ARMS:
            count = raw[arm]['pass_curve'][i]
            groups.append(f'<div class="bars"><span>{label}</span><div class="track">'
                          f'<div style="width:{100*count/64}%"></div></div><b>{count}/64</b></div>')
        groups.append('</div>')
    return ''.join(out + groups + ['<small>首次达到阈值不保证回访时仍然合格。</small></section>'])


def main() -> None:
    text = subprocess.check_output(
        ['pandoc', '-s', '--mathml', '--toc', '--toc-depth=3', '--no-highlight',
         '-H', 'state-readout/style.html', SOURCE.name], cwd=DOCS, text=True)
    text = text.replace('</head>', STYLE + '</head>')
    where = text.index('<table', text.index('第一组正式结果</h3>'))
    text = text[:where] + chart() + text[where:]
    supplements = ['<h2 id="appendices">随页附录与证明</h2>',
                   '<p>点击各标题展开，正文、附录和图表均可离线阅读。代码和原始记录链接按仓库目录解析。</p>']
    for name in SUPPLEMENTS:
        source = (ROOT/'analysis'/f'{name}.md').read_text()
        title = source.splitlines()[0].lstrip('# ')
        part = subprocess.check_output(
            ['pandoc', '-f', 'markdown', '-t', 'html5', '--mathml', '--no-highlight',
             '--id-prefix', name+'-'], input=source, text=True)
        part = re.sub(r'href="(?!https?:|#|mailto:|/)([^"]+)"',
                      lambda m: 'href="../analysis/'+m[1]+'"', part)
        supplements.append(f'<details id="{name}"><summary>{escape(title)}</summary>{part}</details>')
    text = text.replace('</body>', '\n'.join(supplements) + '\n</body>')
    for name in SUPPLEMENTS:
        text = text.replace(f'href="../analysis/{name}.md"', f'href="#{name}"')
    text = text.replace('</body>', """<script>
function expandHash(){
 const node=document.getElementById(decodeURIComponent(location.hash.slice(1)))
 if(node && node.tagName==="DETAILS"){node.open=true;node.scrollIntoView()}
}
addEventListener('hashchange',expandHash)
expandHash()
</script></body>""")
    SOURCE.with_suffix('.html').write_text(text)


if __name__ == '__main__':
    main()
