"""Build the E37 offline report. Calculations read locked local result files."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E37-online.md'
FIRST = ('berth_theory','berth_costs','berth_audit','berth_stats','berth_dialog','berth_pack','berth_reproduce')
MORE = FIRST + tuple(sorted(p.stem for p in (ROOT/'analysis').glob('berth_*.md')
                            if p.stem not in FIRST))
LABEL = dict(keep='继承曲率', reset='只传权重', fresh='逐课重学', ask='加问一次', repair='比较解释')
COLORS = dict(keep='#07786b',reset='#966225',fresh='#455c8b',ask='#a16422',repair='#455c8b')


def data(key: str) -> dict:
    return json.loads((ROOT / 'analysis/results' / f'berth_{key}.json').read_bytes())


def bars(extra: bool = False) -> str:
    key = 'probe' if extra else 'budget'
    title = '分数接近时，追加核验能否纠错？' if extra else '同一批学生的付费与判断'
    choices = [('all','全部课'),('weak','有歧义'),('weak_new','歧义新词'),('weak_replica','歧义原词')] if extra else [
        ('early','首三课'),('middle','中三课'),('late','末三课'),('all','全程')]
    selected = 'weak' if extra else 'late'
    results = data('clarify' if extra else 'score')['estimate']
    groups = ('keep','ask','repair') if extra else ('keep','reset','fresh')
    out = [f'<section class="chart" id="{key}"><h3>{title}</h3>']
    sections = []
    for opt,label in choices:
        prefix = key + opt
        flag = 'checked' if opt==selected else ''
        out.append(f'<input type="radio" name="{key}" id="{prefix}" {flag}><label for="{prefix}">{label}</label>')
        sections.append(f'<style>#{prefix}:checked ~ #v{prefix}{{display:block}}</style>'
                        f'<div id="v{prefix}" class="group"><div class="bars header">'
                        '<span>学生</span><span>每课付费</span><b>卡数</b><b>末考</b><b>达标率</b></div>')
        for name in groups:
            r = results[name][opt]
            n,blind,held = [r[k][0] for k in ('paid' if extra else 'cost','end','held')]
            sections.append(f'<div class="bars"><span>{LABEL[name]}</span><div class="track">'
                            f'<div style="width:{n/12*100:.4f}%;background:{COLORS[name]}"></div></div>'
                            f'<b>{n:.2f}</b><b>{blind:.2%}</b><b>{held:.2%}</b></div>')
        sections.append('</div>')
    note = '新一批 18 人。歧义指首选和次选的语言分数差小于 1。' if extra else '每段 18 人各 3 课。'
    return ''.join(out+sections)+'<small>'+note+' 柱长标尺为 0 至 12 张。达标率统计结课达到 80% 的课占比。</small></section>'


def curve() -> str:
    obs = data('score')['observed']
    values, counts = {}, {}
    options = ''
    for name,label in [('late','末三课'), ('middle','中三课'), ('early','首三课'), ('all','全程')]:
        opts = {key:obs[key][name]['stable'] for key in ('keep','reset','fresh')}
        counts[name] = obs['keep'][name]['count']
        values[name] = dict(**opts,labels=['继承曲率','只传权重','逐课重学'])
        options += f'<option value="{name}">{label}</option>'
    return """
<section id="curve">
<h3>每课付几张卡后能保持 80%？</h3>
<div class="switches"><select id="world" aria-label="选择任务环境">OPTIONS</select>
<label for="paid">已付 <b id="amount">1</b> 张卡<input id="paid" type="range" min="0" max="12" step="1" value="1"></label></div>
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
   const end=12,x=k=>55+470*k/end;
   const d=data[world],n=counts[world];let svg='';
   for(let i=0;i<=4;i++){
     let yy=y(i/4);
     svg+='<path stroke="#c0d3cf" d="M55 '+yy+' H525"/><text text-anchor="end" x="48" y="'+(yy+5)+'">'+i*25+'%</text>';
   }
   for(let i=0;i<=end;i+=2)svg+='<text text-anchor="middle" x="'+x(i)+'" y="242">'+i+'</text>';
   svg+='<path stroke="#7b8787" stroke-dasharray="4,4" d="M'+x(b)+' 15V218"/>';
   let summary=[];
   for(let [key,color,label] of [['keep','#087565',d.labels[0]],['reset','#9b5c14',d.labels[1]],['fresh','#455c8b',d.labels[2]]]){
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
p,details li{overflow-wrap:anywhere}.bars{grid-template-columns:6em auto 3em 5em 5em}
#curve select{border:1px solid #9fbab4;padding:6px 9px;border-radius:6px;background:white;font:inherit;color:#175e52}
#curve svg{font-size:15px;fill:#38534b}#numbers b{white-space:nowrap;display:inline-block}
#curve small{font-size:.85em}#curve input{width:100%}#curve p{margin:8px 0}
.bars b{white-space:nowrap}.bars.header{color:#576973;font-size:0.88em;border-bottom:1px solid #b7ccc8;padding-bottom:7px}.bars.header b{font-weight:500;color:#576973}
@media(max-width:620px){
 .chart,#curve{padding:12px}.chart label{padding:4px 7px;font-size:.8em}.bars.header{font-size:.72em}
 math[display=inline]{display:inline-block;max-width:100%;overflow-x:auto;vertical-align:middle}
 .bars{grid-template-columns:4.4em minmax(30px,1fr) 2.9em 4.5em 4.5em;gap:4px;font-size:11.5px}.bars.header{font-size:11px}.bars.header span:nth-child(2){font-size:10px}
}
</style></head>''')
    for mark,body in [('<!--curve-->',curve()),('<!--budget-->',bars()),('<!--probe-->',bars(True))]:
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
