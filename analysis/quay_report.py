"""Render the local E34 research notebook from locked JSON summaries, Markdown and MathML."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E34-online.md'
FIRST = ('quay_theory', 'quay_live', 'harbor_engine', 'harbor_ring', 'harbor_real',
         'harbor_feedback', 'quay_reproduce', 'quay_audit', 'quay_late_audit')
PREFIXES = ('quay_', 'harbor_engine', 'harbor_feedback', 'harbor_ring', 'harbor_real')
MORE = FIRST + tuple(sorted(p.stem for p in (ROOT/'analysis').glob('*.md')
                            if p.stem.startswith(PREFIXES) and p.stem not in FIRST))
ENV = (('d', 'D · 延长选题', 'late', None, 'aim', 'cold'),
       ('a', 'A · 只换一项', '', 'partial', 'split', 'cold'),
       ('x', 'A · 同时变化', '', 'both', 'split', 'cold'),
       ('s', 'A · 稳定', '', 'stable', 'split', 'cold'),
       ('b', 'B · 多次切换', 'stream', 'mixed', 'carry', 'cold'),
       ('c', 'C · 筛选反馈', 'price', None, 'value', 'cold'))
LABEL = dict(aim='后期择题', carry='沿用 B 策略', uniform='均匀重启', cold='每课从头',
             spread='方差选题', confident='后期实走', random='随机比较', split='分开迁移',
             coupled='联合迁移', value='按收益筛选', public='仅公开轴', passive='只问实走',
             fixed='顺序写满', small='小字典', packed='六位压缩', jointpack='联合压缩',
             nearest='最近邻', twelve='十二次上限')


def read(key: str, world: str | None) -> dict:
    path = 'quay_' + (key+'_' if key else '') + 'score.json'
    out = json.loads((ROOT/'analysis/results'/path).read_bytes())
    return out[world] if world else out


def cost() -> str:
    body = ['<section class="chart"><h3>人均实付和独立末考</h3>']
    views = []
    for env,label,path,world,main,ref in ENV:
        data = read(path, world)
        if set(data) - LABEL.keys():
            raise ValueError('Missing policy label')
        checked = 'checked' if env=='d' else ''
        body.append(f'<input type="radio" name="fees" id="bill{env}" {checked}>'
                    f'<label for="bill{env}">{label}</label>')
        views.append(f'<style>#bill{env}:checked ~ #row{env}{{display:block}}</style>'
                     f'<div class="group" id="row{env}"><small>前两行是主方法与对应的从头对照。'
                     '每人最多 1,152 条。右列为末考正确率。</small>')
        for key in dict.fromkeys((main,ref,*LABEL)):
            if key not in data:
                continue
            bill = data[key]['bill'][0]
            final = data[key]['whole']['final']
            color = '#087565' if key==main else '#aa5421' if key==ref else '#829b95'
            views.append(f'<div class="bars"><span>{LABEL[key]}</span><div class="track">'
                         f'<div style="width:{bill/11.52:.4f}%;background:{color}"></div></div>'
                         f'<b>{bill+1e-9:.2f}</b><b>{final:.2%}</b></div>')
        delta = data[ref]['vs']['bill']
        views.append(f'<small>主方法减对照　{delta[0]:+.2f} [{delta[1]:+.2f}, {delta[2]:+.2f}] 条。'
                     '负数代表少问。</small></div>')
    return ''.join(body+views+['</section>'])


def curve() -> str:
    values, counts = {}, {}
    for k,_,path,world,main,ref in ENV:
        d = read(path, world)
        counts[k] = 1152
        values[k] = dict(prior=d[main]['curve'],reset=d[ref]['curve'],
                         labels=[LABEL[main],LABEL[ref]])
    options = ''.join(f'<option value="{k}">{name}</option>' for k,name,*_ in ENV)
    return """
<section id="curve">
<h3>开课时都未达标，谁先达到 80%？</h3>
<div class="switches"><select id="world" aria-label="选择任务环境">OPTIONS</select>
<label for="paid">已付 <b id="amount">8</b> 条反馈<input id="paid" type="range" min="0" max="32" step="1" value="8"></label></div>
<svg viewBox="0 0 560 255" id="lines" role="img" aria-label="按反馈数统计累计曾达标比例"></svg>
<p id="numbers" aria-live="polite"></p>
<small>计数包括仍未学会的课程。曲线表示到该时刻曾经达标，不代表能就此停止付费。灰虚线是当前选中的反馈数。</small>
</section>
<script>
(()=>{
 const data=VALUES, counts=COUNTS;
 const by=id=>document.getElementById(id),x=k=>55+470*k/32,y=p=>218-194*p;
 function draw(){
   const world=by('world').value,b=+by('paid').value;
   const d=data[world],n=counts[world];let svg='';
   for(let i=0;i<=4;i++){
     let yy=y(i/4);
     svg+='<path stroke="#c0d3cf" d="M55 '+yy+' H525"/><text text-anchor="end" x="48" y="'+(yy+5)+'">'+i*25+'%</text>';
   }
   for(let i=0;i<=32;i+=4)svg+='<text text-anchor="middle" x="'+x(i)+'" y="242">'+i+'</text>';
   svg+='<path stroke="#7b8787" stroke-dasharray="4,4" d="M'+x(b)+' 15V218"/>';
   let summary=[];
   for(let [key,color,label] of [['prior','#087565',d.labels[0]],['reset','#aa5421',d.labels[1]]]){
      let pts=d[key].map((v,i)=>x(i)+','+y(v/n)).join(' ');
      svg+='<polyline points="'+pts+'" fill="none" stroke="'+color+'" stroke-width="3.5"/>';
      svg+='<circle cx="'+x(b)+'" cy="'+y(d[key][b]/n)+'" r="5.5" fill="'+color+'"/>';
      summary.push('<b style="color:'+color+'">'+label+'　'+d[key][b]+' / '+n+'（'+(100*d[key][b]/n).toFixed(1)+'%）</b>');
   }
   by('lines').innerHTML=svg;by('amount').textContent=b;by('numbers').innerHTML=summary.join('　');
 }
 by('world').onchange=draw;by('paid').oninput=draw;draw();
})();
</script>""".replace('OPTIONS',options).replace('VALUES',json.dumps(values)).replace('COUNTS',json.dumps(counts))


def main() -> None:
    opts = ['pandoc','-f','markdown+tex_math_single_backslash','-t','html5','--mathml','--no-highlight']
    doc = subprocess.check_output(opts+['-s','--toc','--toc-depth=2','-H',
        'state-readout/style.html',SOURCE.name],cwd=SOURCE.parent,text=True)
    doc = doc.replace('</head>',STYLE+'''
<style>
#curve{background:#edf4f1;padding:15px 22px;border-radius:12px}
#curve svg{display:block;width:100%;margin:16px 0 4px} #curve h3{margin-top:5px}
.switches{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
.switches label{flex:1 1 130px;font-size:15px}.switches input{display:block;width:100%;accent-color:#147060}
.switches button{border:1px solid #b5cac4;border-radius:7px;background:white;font:inherit;padding:5px 13px;color:#175c51;cursor:pointer}
#outputs{font-weight:650;font-variant-numeric:tabular-nums;line-height:1.6;color:#07665b}
details p{overflow-wrap:anywhere}.bars{grid-template-columns:9em auto 5em 5em}
#curve select{border:1px solid #9fbab4;padding:6px 9px;border-radius:6px;background:white;font:inherit;color:#175e52}
#curve svg{font-size:15px;fill:#38534b}#numbers b{white-space:nowrap;display:inline-block}
#curve small{font-size:.85em}#curve input{width:100%}#curve p{margin:8px 0}
.bars b{white-space:nowrap}
@media(max-width:620px){
 .chart,#curve{padding:12px}.chart label{padding:4px 7px;font-size:.8em}.chart .bars b{white-space:nowrap}
 math[display=inline]{display:inline-block;max-width:100%;overflow-x:auto;vertical-align:middle}
 .bars{grid-template-columns:6em minmax(12px,1fr) 4.5em 4.4em;gap:6px;font-size:.78em}
}
</style></head>''')
    for mark,body in [('<!--curve-->',curve()),('<!--cost-->',cost())]:
        if doc.count(mark)!=1:
            raise ValueError(mark)
        doc = doc.replace(mark,body)
    parts = ['<h2 id="appendices">附录与复验记录</h2><p>点击标题展开。原始记录和程序在工程内。</p>']
    for key in MORE:
        name = key
        md = (ROOT/'analysis'/f'{name}.md').read_text()
        md = md.replace(r'\pmod {17}', r'\;(\mathrm{mod}\,17)')
        md = re.sub(r'\{\\rm\s+([a-zA-Z]+)\}', r'{\\mathrm{\1}}', md)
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
        name = key
        doc = doc.replace(f'href="../analysis/{name}.md"',f'href="#{name}"')
    SOURCE.with_suffix('.html').write_text(doc)


if __name__=='__main__':
    main()
