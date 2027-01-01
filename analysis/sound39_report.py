"""Build the E39 offline report. Calculations read locked local result files."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.bridge_report import STYLE

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E39-online.md'
FIRST = tuple('sound39_'+k for k in ('theory','stats','choice_audit','text','speech','coach',
                                      'reproduce'))
MORE = FIRST + tuple(sorted(p.stem for p in (ROOT/'analysis').glob('sound39_*.md')
                            if p.stem not in FIRST))
LABEL = dict(bank='继承经验',solo='逐课重学',same='同题重学',field='只换地图',risk='只换选题',base='原始方案')
COLORS = dict(bank='#07786b',solo='#455c8b',same='#966225',field='#166792',risk='#aa733b',base='#6f777c')


def data(key: str) -> dict:
    return json.loads((ROOT / 'analysis/results' / f'sound39_{key}.json').read_bytes())


def bars(extra: bool = False) -> str:
    key = 'probe' if extra else 'budget'
    title = 'D　位移选题的独立检验' if extra else 'A　四种策略和逐课重学对照'
    choices = [('early','首三课'),('middle','中三课'),('late','末三课'),('all','全程')]
    selected = 'late'
    results = data('confirm_score' if extra else 'score')['estimate']
    groups = ('bank','solo') if extra else ('base','field','risk','bank','solo')
    out = [f'<section class="chart" id="{key}"><h3>{title}</h3>']
    sections = []
    for opt,label in choices:
        prefix = key + opt
        flag = 'checked' if opt==selected else ''
        out.append(f'<input type="radio" name="{key}" id="{prefix}" {flag}><label for="{prefix}">{label}</label>')
        sections.append(f'<style>#{prefix}:checked ~ #v{prefix}{{display:block}}</style>'
                        f'<div id="v{prefix}" class="group"><div class="bars header">'
                        '<span>学生</span><span>每课提问</span><b>比特</b><b>末考</b><b>达标率</b></div>')
        for name in groups:
            r = results[name][opt]
            n,blind,held = [r[k][0] for k in ('cost','end','held')]
            sections.append(f'<div class="bars"><span>{LABEL[name]}</span><div class="track">'
                            f'<div style="width:{n/16*100:.4f}%;background:{COLORS[name]}"></div></div>'
                            f'<b>{n:.2f}</b><b>{blind:.2%}</b><b>{held:.2%}</b></div>')
        sections.append('</div>')
    note = '每段含 18 名学生各 3 门课，柱长标尺为每课 0 至 16 次点评。达标率为结课正确率达到 80% 的课程比例。'
    return ''.join(out+sections)+'<small>'+note+'</small></section>'


def curve() -> str:
    values, counts = {}, {}
    options = ''
    for code,source in [('A','score'),('D','confirm_score')]:
        obs = data(source)['observed']
        for name,label in [('late','末三课'), ('middle','中三课'), ('early','首三课'), ('all','全程')]:
            slot = code+name
            opts = {key:obs[key][name]['stable'] for key in ('bank','same','solo')}
            counts[slot] = obs['bank'][name]['count']
            values[slot] = dict(**opts,labels=[LABEL[k] for k in ('bank','same','solo')])
            options += f'<option value="{slot}">{code} · {label}</option>'
    return """
<section id="curve">
<h3>获得几次点评后，能保持 80% 至结课？</h3>
<div class="switches"><select id="world" aria-label="选择任务环境">OPTIONS</select>
<label for="paid">已付 <b id="amount">2</b> 次点评<input id="paid" type="range" min="0" max="16" step="1" value="2"></label></div>
<svg viewBox="0 0 560 255" id="lines" role="img" aria-label="按反馈数统计持续达标比例"></svg>
<p id="numbers" aria-live="polite"></p>
<small>同题重学只读继承组买到的记录。分母保留全部未达标课程。曲线统计此后一直达标至结课的课程，按最终轨迹回看。灰虚线是当前选中的反馈数。</small>
</section>
<script>
(()=>{
 const data=VALUES, counts=COUNTS;
 const by=id=>document.getElementById(id),y=p=>218-194*p;
 function draw(){
   const world=by('world').value,b=+by('paid').value;
   const end=16,x=k=>55+470*k/end;
   const d=data[world],n=counts[world];let svg='';
   for(let i=0;i<=4;i++){
     let yy=y(i/4);
     svg+='<path stroke="#c0d3cf" d="M55 '+yy+' H525"/><text text-anchor="end" x="48" y="'+(yy+5)+'">'+i*25+'%</text>';
   }
   for(let i=0;i<=end;i+=2)svg+='<text text-anchor="middle" x="'+x(i)+'" y="242">'+i+'</text>';
   svg+='<path stroke="#7b8787" stroke-dasharray="4,4" d="M'+x(b)+' 15V218"/>';
   let summary=[];
   for(let [key,color,label] of [['bank','#087565',d.labels[0]],['same','#9b5c14',d.labels[1]],['solo','#455c8b',d.labels[2]]]){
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


def bills() -> str:
    """Interactive audit of costs after the common first six courses."""
    base,seq = data('life_score'),data('stream_score')
    cards = [('单库持续',base,'plain'),('逐课重学',base,'solo'),
             ('独立监控',base,'grow'),('逐次预测',seq,'grow'),('预分配双库',seq,'two')]
    items = []
    for label,source,name in cards:
        row = source['observed'][name]['all']
        items.append([label,row['paid'],row['monitor'],source['ledger'][name]['review'][1],row['held']])
    return """
<section class="chart" id="ledger">
<h3>算上监控，谁真正少问了？</h3>
<div class="bill-controls">
<label><input id="mon" type="checkbox" checked> 加监控</label>
<label><input id="rev" type="checkbox" checked> 加回访</label>
</div>
<div id="expenses" aria-live="polite"></div>
<small>共 18 名模拟学生，横条满刻度 2,500 次。绿色为教学，棕色为监控，蓝色为回访。末列为有稳定目标的 126 门课中达标门数。独立监控与逐次预测都按需分配，预分配双库也用逐次预测。五组共用前六课的记录，不计入分叉后的比较。</small>
</section>
<script>
(()=>{
 const rows=INFO,m=document.getElementById('mon'),r=document.getElementById('rev');
 function paint(){
   let title='<div class="bill"><span>方案</span><span>反馈构成</span><b>总数</b><b>达标</b></div>';
   for(let [name,a,b,c,d] of rows){
     if(!m.checked)b=0;
     if(!r.checked)c=0;
     let bar=[[a,'#087565'],[b,'#b26a23'],[c,'#536b98']].map(([n,color])=>'<i style="width:'+n/25+'%;background:'+color+'"></i>').join('');
     title+='<div class="bill"><span>'+name+'</span><div class="pay" title="教学 '+a+'，监控 '+b+'，回访 '+c+'">'+bar+'</div><b>'+(a+b+c)+'</b><b>'+d+'</b></div>';
   }
   document.getElementById('expenses').innerHTML=title;
 }
 m.onchange=paint;r.onchange=paint;paint();
})();
</script>""".replace('INFO',json.dumps(items,ensure_ascii=False))


def main() -> None:
    opts = ['pandoc','-f','markdown+tex_math_single_backslash','-t','html5','--mathml','--no-highlight']
    doc = subprocess.check_output(opts+['-s','--toc','--toc-depth=2','-H',
        'state-readout/style.html',SOURCE.name],cwd=SOURCE.parent,text=True)
    doc = doc.replace('</head>',STYLE+'''
<style>
#ledger h3{margin:0 0 12px}.bill-controls{display:flex;gap:12px;flex-wrap:wrap}
#ledger .bill-controls label{display:flex;align-items:center;gap:5px;cursor:pointer}
#ledger input{accent-color:#007364;position:static;opacity:1;width:auto;display:inline}
#expenses{margin:14px 0}.bill{display:grid;grid-template-columns:5.5em 1fr 3em 2.5em;gap:7px;margin:10px 0;align-items:center;font-size:clamp(12px,2.1vw,16px)}
.bill b{font-variant-numeric:tabular-nums;text-align:right}.bill .pay{height:15px;overflow:hidden;display:flex;background:#d9e5e4;border-radius:4px}.pay i{display:block}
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
 .chart,#curve{padding:12px}#curve svg{font-size:19px}.chart label{padding:4px 7px;font-size:.8em}.bars.header{font-size:.72em}
 math[display=inline]{display:inline-block;max-width:100%;overflow-x:auto;vertical-align:middle}
 .bars{grid-template-columns:4.4em minmax(30px,1fr) 2.9em 4.5em 4.5em;gap:4px;font-size:11.5px}.bars.header{font-size:11px}.bars.header span:nth-child(2){font-size:10px}
}
</style></head>''')
    for mark,body in [('<!--bills-->',bills()),('<!--curve-->',curve()),('<!--budget-->',bars()),('<!--probe-->',bars(True))]:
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
