"""Offline E30 report with a probability calculator and the observed feedback bill."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E30-online.md'
FIRST = ('theory', 'live', 'orth', 'cost', 'engine', 'reproduce')
MORE = FIRST+tuple(sorted(p.stem[6:] for p in (ROOT/'analysis').glob('tidal_*.md')
                         if p.stem[6:] not in FIRST))


def read(key: str) -> dict:
    return json.loads((ROOT/'analysis/results'/f'tidal_{key}.json').read_bytes())


def survival() -> str:
    counts = read('law')['scores']['inject']['fresh']
    assert (counts['right'], counts['reversed'], counts['lost'])==(22, 1, 1)
    return """
<section id="calculator">
<h3>一句话的错误会延续多久</h3>
<p>24 个词中，<strong id="right">22</strong> 个正确。拖动滑块，试试只修复其中一类错误。</p>
<div class="switches">
<label>误覆盖 <output id="nLost">1</output> 句<input type="range" min="0" max="12" value="1" id="lost"></label>
<label>反向执行 <output id="nFlip">1</output> 句<input type="range" min="0" max="12" value="1" id="flip"></label>
<button id="restore">回到实测</button>
</div>
<svg viewBox="0 0 660 253" role="img" aria-label="在相同语言分布下，连续修订一至三十二轮的成对全对率">
<g stroke="#c7d9d6" stroke-width="1"><path d="M53 13H625 M53 63H625 M53 113H625 M53 163H625 M53 213H625"/></g>
<path stroke="#b0732b" stroke-width="1.5" stroke-dasharray="5 4" d="M53 53H625"/>
<g fill="currentColor" font-size="15" text-anchor="end">
<text x="47" y="18">100%</text><text x="47" y="118">50%</text><text x="47" y="218">0%</text></g>
<g fill="currentColor" font-size="15" text-anchor="middle"><text x="53" y="236">1轮</text><text x="182" y="236">8轮</text>
<text x="330" y="236">16轮</text><text x="477" y="236">24轮</text><text x="622" y="236">32轮</text>
<text x="585" y="46" fill="#935c1c">目标 80%</text></g>
<polyline id="measured" fill="none" stroke="#547899" stroke-dasharray="4 4" stroke-width="2"/>
<polyline id="live" fill="none" stroke="#007260" stroke-width="3.5" stroke-linejoin="round"/>
</svg>
<div id="outputs" aria-live="polite"></div>
<small>绿色为当前理论值，蓝色虚线为内部组实测错误数对应的理论值。起始时两条线重叠。每轮独立等概率抽词。</small>
</section>
<script>
(()=>{
 const get=k=>document.getElementById(k)
 function update(){
  const lost=Number(get('lost').value),wrong=Number(get('flip').value),p=(24-wrong-lost)/24,q=wrong/24
  get('nLost').value=lost
  get('nFlip').value=wrong
  get('right').textContent=24-lost-wrong
  const y=n=>.5*((p+q)**n+(p-q)**n)
  const pts=Array.from({length:32},(_,i)=>(53+572*i/31)+','+(213-200*y(i+1))).join(' ')
  get('live').setAttribute('points',pts)
  get('outputs').textContent=[1,8,16,32].map(n=>n+' 轮 '+(100*y(n)).toFixed(2)+'%').join('　 ·　')
 }
 get('lost').oninput=get('flip').oninput=update
 get('restore').onclick=()=>{get('lost').value=get('flip').value=1;update()}
 update()
 get('measured').setAttribute('points',get('live').getAttribute('points'))
})()
</script>"""


def cost() -> str:
    data = read('stream_score')['stats']
    groups = [('paid', 140, '新反馈', '新 64 句中实际购买的判断，越低越省。'),
              ('all', 260, '含先修', '从零起算。除未先修组，所有学生都已获得 128 次先修反馈。'),
              ('success', 1, '末考过线', '同时通过普通卷和相对卷的学生比例。'),
              ('online', 1, '实际行动', '学生接收反馈之前的选择正确率。')]
    names = [('early', '按需追问'), ('fresh', '未先修再学'), ('random', '同费随机'),
             ('none', '先修后不问'), ('all', '每次都问'), ('cue', '只用语义线索')]
    html = ['<section class="chart"><h3>64 句新指令 · 32 名学生</h3>']
    views = []
    for i, (k, maximum, label, note) in enumerate(groups):
        sel = 'checked' if i==0 else ''
        html.append(f'<input type="radio" name="fee" id="tab-{k}" {sel}><label for="tab-{k}">{label}</label>')
        views.append(f'<style>#tab-{k}:checked ~ #plot-{k}{{display:block}}</style>'
                     f'<div class="group" id="plot-{k}"><small>{note}</small>')
        for name, title in names:
            mean, low, high = data[name]['score'][k]
            def fmt(x):
                return f'{x:.2%}' if maximum==1 else f'{x:.2f}'
            views.append(f'<div class="bars" title="95% 区间 [{fmt(low)}, {fmt(high)}]"><span>{title}</span>'
                         f'<div class="track"><div style="width:{100*mean/maximum:.5f}%"></div></div>'
                         f'<b>{fmt(mean)}</b></div>')
        views.append('</div>')
    return ''.join(html+views+['<small>每个学生的教学顺序独立。悬停查看按学生重抽的区间。</small></section>'])


def main() -> None:
    opts = ['pandoc','-f','markdown+tex_math_single_backslash','-t','html5','--mathml','--no-highlight']
    doc = subprocess.check_output(opts+['-s','--toc','--toc-depth=2','-H',
        'state-readout/style.html',SOURCE.name],cwd=SOURCE.parent,text=True)
    doc = doc.replace('</head>',STYLE+'''
<style>
#calculator{background:#edf4f1;padding:15px 22px;border-radius:12px}
#calculator svg{display:block;width:100%;margin:16px 0 4px} #calculator h3{margin-top:5px}
.switches{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
.switches label{flex:1 1 130px;font-size:15px}.switches input{display:block;width:100%;accent-color:#147060}
.switches button{border:1px solid #b5cac4;border-radius:7px;background:white;font:inherit;padding:5px 13px;color:#175c51;cursor:pointer}
#outputs{font-weight:650;font-variant-numeric:tabular-nums;line-height:1.6;color:#07665b}
details p{overflow-wrap:anywhere}.bars{grid-template-columns:12em auto 5em}.bars b{white-space:nowrap}
@media(max-width:620px){
 math[display=inline]{display:inline-block;max-width:100%;overflow-x:auto;vertical-align:middle}
 .bars{grid-template-columns:7.4em auto 4.6em;gap:6px;font-size:.88em}
}
</style></head>''')
    for mark,body in [('<!--survival-->',survival()),('<!--cost-->',cost())]:
        if doc.count(mark)!=1:
            raise ValueError(mark)
        doc = doc.replace(mark,body)
    parts = ['<h2 id="appendices">附录与复验记录</h2><p>点击标题展开。原始记录和程序在工程内。</p>']
    for key in MORE:
        name = 'tidal_'+key
        md = (ROOT/'analysis'/f'{name}.md').read_text()
        title = escape(md.splitlines()[0].lstrip('# '))
        part = subprocess.check_output(opts+['--id-prefix',name+'-'],input=md,text=True)
        part = re.sub(r'href="(?!https?:|#|mailto:|/)([^"]+)"',
                      lambda m:'href="../analysis/'+m[1]+'"',part)
        parts.append(f'<details id="{name}"><summary>{title}</summary>{part}</details>')
    doc = doc.replace('</body>','\n'.join(parts)+'''
<script>
function follow(){
 const el=document.getElementById(decodeURIComponent(location.hash.slice(1)))
 if(el && el.tagName==="DETAILS"){el.open=true;el.scrollIntoView()}
}
addEventListener("hashchange",follow)
follow()
</script></body>''')
    for key in MORE:
        name = 'tidal_'+key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()

