"""Generate the E46 offline research report from sealed results and notes."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re
import subprocess

from analysis.soundings45_report import STYLE, DESIGN, panel

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'docs/MQR-E46-online.md'
FIRST = tuple('strait46_'+k for k in ('audit','matched','probe','guard','shared','shared_audit',
                                       'coach','panel_audit','reproduce'))
MORE = FIRST+tuple(sorted(p.stem for p in (ROOT/'analysis').glob('strait46_*.md') if p.stem not in FIRST))
NAMES = dict(switch='动态加权',fixed='最近继承',reset='从头学习',blend='普通混合',
             shuffle='错配经验',probe='换第二问')


def result(name: str) -> dict:
    """No individual user data. Only read immutable, scripted results."""
    return json.loads((ROOT/f'analysis/results/strait46_{name}.json').read_bytes())


def courses() -> dict:
    data = result('stream')['estimate']
    data['probe'] = result('probe')['estimate']
    return {label:data[k] for k,label in NAMES.items()}


def chart() -> str:
    rows = courses()
    series = {name:{k:[v['passed'],v['count'],v['cost'][0],v['stable'][0]] for k,v in d.items()}
              for name,d in rows.items()}
    opts = dict(change='两次改义',shock='改义后第一课',following='改义后另两课',stable='稳定复用',
                recovery='两次恢复',novel='第八段 · 新组合',wording='第九段 · 新说法',all='全部课程')
    labels = ('初识 A','重复 A','初识 B','改义 A','恢复 B','改义 B','恢复 A')
    opts.update({f'p{i+1}':f'第 {i+1} 段 · '+s for i,s in enumerate(labels)})
    choices = ''.join(f'<option value="{k}">{s}</option>' for k,s in opts.items())
    return panel('curve','旧经验在哪个阶段有用？',
        f'<label>选择课程　<select id="phase">{choices}</select></label>','numbers',"""
 h=legend('结课通过','付费','持续')
 for(const [name,row] of Object.entries(data)){
  const [n,total,fee,kept]=row[k]
  h+=metric(name,n,total,fee.toFixed(2),kept.toFixed(2))
 }
""",'条形显示结课通过率。付费和持续用时按每课答复数计算。持续用时要求达标后未再跌破，未达计 5。蓝色为追加实走。',series)


def questions() -> str:
    series = {name:[[r[0],r[1],r[3]] for r in d['change']['credit']] for name,d in courses().items()}
    return panel('mix','刚改义时，买到第几答才认出来？',
        '<label>已购买 <b id="step"></b> 答<input id="lesson" type="range" min="0" max="4" value="2"></label>',
        'sizes',"""
 document.getElementById('step').textContent=k
 h=legend('时刻正确','区域','联合')
 for(const [name,row] of Object.entries(data)){
  const [n,s,j]=row[k]
  h+=metric(name,n,108,s,j)
 }
""",'同一批 108 门。时刻和区域按边际首选，联合要求整个三元组为唯一首选。并列不算正确。各组只收到真实购买的答复，提前停问后沿用原判。',series)


def retention() -> str:
    series = {}
    labels = dict(plain='普通更新',scale='同向缩步',replay='一次回放',project='正交投影',
                  lift='尺度补偿',slack='间隔下界',preserve='保留方向')
    for n in ('guard','guard_slack','shared'):
        result_set = result(n)
        for key,r in result_set['estimates'].items():
            prefix,mode = key.split('_')
            large = n=='shared'
            l = result_set['ledger'][key]
            group = ('126' if large else '42')+prefix
            series.setdefault(group,{})[labels[mode]] = [
                l['novel'] if large else l['passed']['novel'],
                r['drop' if large else 'old_loss'][0],r['minimum' if large else 'old_min'][0]]
    return panel('matrix','旧课最差时怎样，新课还有多少能通过？',
       '<label>共享读出　<select id="group"><option value="126id">126 参数 · 给课号</option>'
       '<option value="126public">126 参数 · 仅公开键</option><option value="42id">42 参数 · 给课号</option>'
       '<option value="42public">42 参数 · 仅公开键</option></select></label>','grid',"""
 h=legend('新课通过','跌幅','最低')
 for(const [name,[n,loss,worst]] of Object.entries(data[k])){
  h+=metric(name,n,54,(100*loss).toFixed(1),(100*worst).toFixed(1))
 }
""",'新组合为 54 门。跌幅按每门旧课自结课后最深跌落的百分点取平均。最低是对应最低准确率的平均百分数。两套读出对应的学生、反馈与考卷均不同，组内比较才有意义。',series)


def main() -> None:
    opts = ['pandoc','-f','markdown+tex_math_single_backslash','-t','html5','--mathml','--no-highlight']
    doc = subprocess.check_output(opts+['-s','--toc','--toc-depth=2','-H',
        'state-readout/style.html',SOURCE.name],cwd=SOURCE.parent,text=True)
    doc = doc.replace('</head>',STYLE+DESIGN)
    for mark,body in [('<!--plot-->',chart()),('<!--maps-->',retention()),('<!--guard-->',questions())]:
        if doc.count(mark)!=1:
            raise ValueError(mark)
        doc = doc.replace(mark,body)
    parts = ['<h2 id="appendices">附录与复验记录</h2><p>点击标题展开。原始记录和程序在工程内。</p>']
    for key in MORE:
        name = key
        md = (ROOT/'analysis'/f'{name}.md').read_text()
        md = md.replace(r'\pmod {17}', r'\;(\mathrm{mod}\,17)')
        md = re.sub(r'\{\\rm\s+([a-zA-Z]+)\}', r'{\\mathrm{\1}}', md)
        md = md.replace(r'5.57\\times',r'5.57\times')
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
