"""Build the E36 offline report. Calculations read locked local result files."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E36-online.md'
FIRST = ('cove_theory','cove_live','cove_engine','cove_query','cove_dialog','cove_reproduce')
MORE = FIRST + tuple(sorted(p.stem for p in (ROOT/'analysis').glob('cove_*.md')
                            if p.stem not in FIRST))
LABEL = dict(bank='分项经验',fresh='每课重学',pool='混合经验',hazard='允许重启',audit='重启加核验')
COLORS = dict(bank='#07786b',fresh='#ad501d',pool='#8395a2',hazard='#628746',audit='#244c7e')


def data(key: str) -> dict:
    return json.loads((ROOT / 'analysis/results' / f'cove_{key}.json').read_bytes())


def bars(shift: bool = False) -> str:
    key = 'shift' if shift else 'budget'
    title = '当老师不再沿用以前的规则' if shift else '每门实付、末考与实走'
    choices = [('change','改变首轮'),('after','改变末段'),('stable','稳定末段'),('random','每课随机')] if shift else [
        ('first','首六门'),('middle','中六门'),('last','末六门'),('all','全程'),
        ('board','棋面优先'),('time','历史优先'),('mix','连续权衡')]
    selected = 'change' if shift else 'last'
    results = data('shift' if shift else 'score')['summary']
    mapping = dict(change=('shift','change'),after=('shift','late'),stable=('stable','late'),random=('random','all'))
    out = [f'<section class="chart" id="{key}"><h3>{title}</h3>']
    sections = []
    for opt,label in choices:
        prefix = key + opt
        flag = 'checked' if opt==selected else ''
        out.append(f'<input type="radio" name="{key}" id="{prefix}" {flag}><label for="{prefix}">{label}</label>')
        if shift:
            env, field = mapping[opt]
            group = results[env][field]
            values = [(k, group[k][:3]) for k in ('bank','hazard','audit','fresh')]
        else:
            values = [(k, results[opt][k]['mean'][:3]) for k in ('bank','pool','fresh')]
        sections.append(f'<style>#{prefix}:checked ~ #v{prefix}{{display:block}}</style>'
                        f'<div id="v{prefix}" class="group"><div class="bars header">'
                        '<span>学生</span><span>点评</span><b>条数</b><b>末考</b><b>实走</b></div>')
        for name,(n,blind,play) in values:
            sections.append(f'<div class="bars"><span>{LABEL[name]}</span><div class="track">'
                            f'<div style="width:{n/7*100:.4f}%;background:{COLORS[name]}"></div></div>'
                            f'<b>{n:.2f}</b><b>{blind:.2%}</b><b>{play:.2%}</b></div>')
        sections.append('</div>')
    note = '各阶段按 32 册配对。改变首轮是改口后的前三门，末段是最后六门。' if shift else '16 册。按规则分组时包含首、中、末各段。'
    return ''.join(out + sections) + '<small>' + note + ' 每题一条答复，柱长标尺为 0 至 7 条。</small></section>'


def curve() -> str:
    rows = data('score')['rows']
    values, counts = {}, {}
    options = ''
    for name, label, sl in [('last','末六门',slice(12,None)), ('middle','中六门',slice(6,12)),
                            ('first','首六门',slice(6)), ('all','全程',slice(None))]:
        opts = {}
        for mode,field in [('bank','prior'),('fresh','reset')]:
            a = [r['stable'] for student in rows for r in student[mode][sl]]
            opts[field] = [sum(x <= b for x in a) for b in range(33)]
            counts[name] = len(a)
        values[name] = dict(**opts,labels=['分项经验','每课重学'])
        options += f'<option value="{name}">{label}</option>'
    return """
<section id="curve">
<h3>付过几条反馈后能保持 80%？</h3>
<div class="switches"><select id="world" aria-label="选择任务环境">OPTIONS</select>
<label for="paid">已付 <b id="amount">1</b> 条反馈<input id="paid" type="range" min="0" max="32" step="1" value="1"></label></div>
<svg viewBox="0 0 560 255" id="lines" role="img" aria-label="按反馈数统计持续达标比例"></svg>
<p id="numbers" aria-live="polite"></p>
<small>计数包括仍未学会的课程。曲线统计此后一直达标至结课的课程，按最终轨迹回看。灰虚线是当前选中的反馈数。</small>
</section>
<script>
(()=>{
 const data=VALUES, counts=COUNTS;
 const by=id=>document.getElementById(id),y=p=>218-194*p;
 function draw(){
   const world=by('world').value,b=+by('paid').value;
   const end=b<=8?8:b<=16?16:32,x=k=>55+470*k/end;
   const d=data[world],n=counts[world];let svg='';
   for(let i=0;i<=4;i++){
     let yy=y(i/4);
     svg+='<path stroke="#c0d3cf" d="M55 '+yy+' H525"/><text text-anchor="end" x="48" y="'+(yy+5)+'">'+i*25+'%</text>';
   }
   for(let i=0;i<=end;i+=end/8)svg+='<text text-anchor="middle" x="'+x(i)+'" y="242">'+i+'</text>';
   svg+='<path stroke="#7b8787" stroke-dasharray="4,4" d="M'+x(b)+' 15V218"/>';
   let summary=[];
   for(let [key,color,label] of [['prior','#087565',d.labels[0]],['reset','#aa5421',d.labels[1]]]){
      let pts=d[key].slice(0,end+1).map((v,i)=>x(i)+','+y(v/n)).join(' ');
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
details p{overflow-wrap:anywhere}.bars{grid-template-columns:6em auto 3em 5em 5em}
#curve select{border:1px solid #9fbab4;padding:6px 9px;border-radius:6px;background:white;font:inherit;color:#175e52}
#curve svg{font-size:15px;fill:#38534b}#numbers b{white-space:nowrap;display:inline-block}
#curve small{font-size:.85em}#curve input{width:100%}#curve p{margin:8px 0}
.bars b{white-space:nowrap}.bars.header{color:#576973;font-size:0.88em;border-bottom:1px solid #b7ccc8;padding-bottom:7px}.bars.header b{font-weight:500;color:#576973}
@media(max-width:620px){
 .chart,#curve{padding:12px}.chart label{padding:4px 7px;font-size:.8em}.bars.header{font-size:.72em}
 math[display=inline]{display:inline-block;max-width:100%;overflow-x:auto;vertical-align:middle}
 .bars{grid-template-columns:5.5em minmax(12px,1fr) 2.6em 4.5em 4.5em;gap:4px;font-size:.72em}
}
</style></head>''')
    for mark,body in [('<!--curve-->',curve()),('<!--budget-->',bars()),('<!--shift-->',bars(True))]:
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
