"""Paired verification report."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from xml.sax.saxutils import escape
from PIL import Image
import fitz,shutil,subprocess
R=Path(__file__).resolve().parent
name='Joint_Readout_Validation_ZH.pdf'
out=R/'output/pdf'/name
out.parent.mkdir(exist_ok=True,parents=True)
for k,g in [('R','msyh'),('B','msyhbd')]:
    fm.registerFont(TTFont(k,'C:/Windows/Fonts/'+g+'.ttc',subfontIndex=0))
W,H=A4
X=45;T=W-2*X
p=canvas.Canvas(str(out),pagesize=A4,pageCompression=1)
p.setTitle("量子电路先导测量的代价 | 单基联合读出验证")
p.setAuthor('Paired readout validation')
ink='#112C40';body='#223B4B';teal='#006961';muted='#496575';gold='#9F421F';bg='#EAF4F2';pale='#F0F5F7'
def txt(x,y,s,sz=11,f='R',color=ink,right=False):
    p.setFont(f,sz);p.setFillColor(colors.HexColor(color))
    if right:p.drawRightString(x,H-y,s)
    else:p.drawString(x,H-y,s)
def box(x,y,w,h,col):
    p.setFillColor(colors.HexColor(col));p.rect(x,H-y-h,w,h,stroke=0,fill=1)
def para(s,size=11.1,lead=19.5,space=11,color=body,indent=0,font='R'):
    global y
    pm=Paragraph(escape(s),ParagraphStyle('txt',fontName=font,fontSize=size,leading=lead,textColor=colors.HexColor(color),wordWrap='CJK',splitLongWords=False))
    _,h=pm.wrap(T-indent,900);pm.drawOn(p,X+indent,H-y-h);y+=h+space
def title(no,section,cn,sub):
    global y
    txt(X,38,'QST    /    READOUT     +     2026.12.18',9,'B',teal);txt(W-X,38,section,9,'B',muted,True)
    box(X,50,T,1,'#B9CCD1');box(X,50,65,2,teal)
    txt(X,91,cn,21,'B');txt(X,114,sub,10,'R',muted)
    p.bookmarkPage('p'+str(no));p.addOutlineEntry(cn,'p'+str(no),0)
    y=137
def head(s):
    global y
    y+=10;txt(X,y+13,s,13,'B',ink);y+=26
def tab(headers,rows,widths,sz=10,rh=27):
    global y
    widths=[w*T/sum(widths) for w in widths]
    for j,row in enumerate([headers]+rows):
        box(X,y,T,rh,ink if j==0 else (pale if j%2==1 else '#FFFFFF'));xx=X
        for i,(s,w) in enumerate(zip(row,widths)):
            font='B' if j==0 or i==0 else 'R'
            width=fm.stringWidth(s,font,sz)
            if width>w-9:raise ValueError((s,width,w))
            txt(xx+6,y+rh*.5+sz*.35,s,sz,font,'#FFFFFF' if j==0 else (teal if i==0 else body))
            xx+=w
        y+=rh
    box(X,y,T,.65,'#BBD0D4');y+=10
def call(lead,content):
    global y
    pm=Paragraph(escape(content),ParagraphStyle('ca',fontName='R',fontSize=10.4,leading=17.5,wordWrap='CJK',textColor=colors.HexColor(ink)))
    _,h=pm.wrap(T-32,200)
    box(X,y,T,h+44,bg);box(X,y,3,h+44,teal)
    txt(X+15,y+19,lead,11.5,'B',teal);pm.drawOn(p,X+15,H-y-h-26);y+=h+54
def end(n):
    print(n,round(y))
    assert y<781,(n,y)
    box(X,787,T,.7,'#B9CCD1')
    txt(X,808,'独立计算验证     /     六比特模拟   ·   同一电路配对比较',8.6,'R',muted)
    txt(W-X,808,'TRACK 1      /      0%d    OF    06'%n,8.6,'B',teal,True)
    p.showPage()
import pandas as pd, json
res=R/'results'
audit=pd.read_csv(R/'audit_summary.csv')
ver=json.loads((res/'verified.json').read_text())
A=pd.read_csv(res/'actions.csv').set_index(['family','m','rule'])
B=pd.read_csv(res/'bounds.csv').set_index(['family','m','set'])
D=pd.read_csv(res/'loss.csv').set_index(['family','m','action'])
rev=pd.read_csv(res/"reversals.csv").set_index(["family","action"])
G=[(f,m) for f in ['chain','ladder'] for m in [20,30,40]]
def tag(f):return 'CX' if f=='chain' else 'CZ'
def point(x,k=2):
    if abs(x)<.5*10**(-k):return f'{0:.{k}f}'
    return f'{x:+.{k}f}'.replace('-','−')
def pct(x):return f'{x:.2f}%'
def top(f,m):return [tag(f),str(m)]
title(1,'MAIN FINDING','保留联合读数后，原收益限制不再普遍成立','Track 1   /   先导选择与联合读出   ·   192 条六比特电路   ·   三种先导长度   ·   五类等权偏差')
call('结论    原公式成立，原来的排除结论不能外推','每臂每个确认输入仍只测 300 次。直接用该设置的全部 63 个非平凡奇偶量确认，相对原全样本 Q120 的检出率提高 6.64 至 10.91 个百分点。六种设计的校正下限都高于 1 点。')
head('能实际执行的反例')
para('先导阶段按原规则找出配对统计量绝对值最大的 Pauli 量，再取原列表中第一个兼容乘积基。余下输入全部用这个基确认。该规则不需要真实偏差，也不根据风险警报回退到 Q。')
tab(['电路','先导对','原 Q120','单基 J63','增益（点）','校正下限','误报率'],
    [top(f,m)+[pct(A.loc[f,m,'Q120'].rate),pct(a.rate),point(a.delta_Q120),point(a.lower48),pct(a.null)]
    for f,m in G for a in [A.loc[f,m,'first_J63']]],[48,55,73,73,84,77,95],9.8,27)
para('六位串有 64 种结果，63 个非恒等奇偶量与总计数可还原直方图。最后一列是未变化任务的经验拒绝率。八条新增规则与六种设计共 48 项，报告组内近似同时 95% 单侧下限。标称检验水平为 5%。',9.7,16.5,7,muted)
head('哪一项原结论需要收窄')
para('原 F 只读所选奇偶值，Q 用 15 个基中的 153 个低阶量，Q120 是使用全部 120 对输入的 Q。原数值结论在该范围内复现。加入联合读出后，始终选 J63 已经是一条可执行的规则，最优选择器的功效至少达到这条规则的水平。')
para('这一比较同时改变了保留的统计量和测量分配。要估计先导选基本身的作用，还需在同样的读出规则下比较独立随机选基，并允许广覆盖一侧也保留高阶信息。第 3 页给出配对结果。')
end(1)

title(2,'REPLACEMENT  /  EXPANSION','替换聚焦检验与扩展选择范围','相对 Q120 的收益上限均以百分点计。上限是对最优选择收益的约束，不能直接当成实际检出增益。')
head('先复现原设计，再放开联合读出')
tab(['族','先导对','原 F / Q','改用 J21','改用 J63','首基扩展','双规则扩展'],
    [top(f,m)+[point(B.loc[f,m,k][col],3) for k,col in [('original','upper6'),('first_J21','upper12'),('first_J63','upper12'),('first_all','upper36'),('both_all','upper36')]]
    for f,m in G],[44,55,74,77,77,81,97],9.8,26)
para('原列按六项校正。替换列在 Q 与指定联合检验之间选择，主分析按十二项校正。首基扩展可选 Q、F、J21、J63。双规则扩展还允许 Energy 选基的两种联合检验。两列按 36 项校正。',9.7,16.5,7,muted)
head('只使用一体和二体量，效果是否还在')
para('J21 使用同一基中的 6 个单体与 15 个双体量，保持与原 Q120 相同的最高阶数。Energy 从原列表中兼容所选坐标的基里，选取先导标准化差异平方和最大的基。')
tab(['族','先导对','首基 J21','校正下限','Energy J21','校正下限','Energy J63'],
    [top(f,m)+[point(A.loc[f,m,k][col]) for k,col in [('first_J21','delta_Q120'),('first_J21','lower48'),('energy_J21','delta_Q120'),('energy_J21','lower48'),('energy_J63','delta_Q120')]]
    for f,m in G],[42,56,80,76,91,74,86],9.6,25)
para('下表为可执行规则相对 Q120 的实际增益。首基 J21 在 CZ 的 30 和 40 对时，校正下限超过 1 点。Energy J21 在两族的 30 和 40 对时均达到这一标准。即使只允许低阶量，也不能沿用原有排除结论。'.replace('下表','第二张表'))
para('大于 1 的上限只表示无法排除该收益。可执行策略的下限超过 1，才为超过这一门槛提供直接证据。',9.8,16.6,6,teal)
end(2)

title(3,'MATCHED CONTROLS','保留更多信息和选择测量基各有多大作用','探索性对照   /   在主分析后追加   ·   使用相同电路和输入   ·   以首个兼容基的 J63 为例')
C=pd.read_csv(res/'comparison.csv').set_index(['family','m','rule','reference'])
CR=pd.read_csv(res/'comparator_rates.csv').set_index(['family','m','rule'])
def diff(f,m,k):return C.loc[f,m,'first_J63',k]
head('两个参照都能读取完整六位结果')
para('随机基方案先从原 15 个乘积基中等概率抽一个，整次确认保持不变。广覆盖方案 Qwide 在原 Q120 的同一批读数上保留全部阶数，按命中次数合并重复坐标，共 763 个不同的量。')
tab(['族','先导对','先导选基','随机基留样','随机基全用','广覆盖全用','相对广覆盖'],
    [top(f,m)+[pct(CR.loc[f,m,k].detection) for k in ('first_J63','rand63','fixed63','full')]+[point(diff(f,m,'full').pp)] for f,m in G],
    [36,49,75,81,82,86,96],9.6,26)
para('前四个结果列是检出率，末列是差值（百分点）。随机基留样与 J63 的制备、设置和确认样本量完全匹配。随机基全用省去先导，使用全部 120 对输入，制备总数相同、设置更少。',9.6,16.7,5,muted)
head('首个兼容基的 J63 相对不同基准的净增益')
def pair(a):return point(a.pp)+'  ['+point(a.lo)+', '+point(a.hi)+']'
tab(['族','先导对','相对随机基留样','相对随机基全用','相对 Qwide 下限'],
    [top(f,m)+[pair(diff(f,m,'rand63')),pair(diff(f,m,'fixed63')),point(diff(f,m,'full').lower24)] for f,m in G],
    [33,52,151,151,118],9.35,24)
para('单位为百分点。括号内是整电路配对的点态 95% 区间。最后一列是对四条联合读出规则和六种设计作 24 项校正的探索性单侧下限。',9.65,16.2,6,muted)
para('对随机基全用也作 24 项校正后，CX 三个下限均小于零，CZ 均超过 3 点。若用 Energy 选基，30 对时两族相对随机基全用的增益为 2.42 和 5.87 点，校正下限为 1.38 和 4.77 点。',10.7,18,5,teal)
end(3)
title(4,'LOSS TRANSFER','旧规则的损失反转几乎消失','固定原预警阈值，收到警报时仍使用 Q。只把原来执行 F 的任务换成联合检验。')
head('同一警报规则产生不同的损失结构')
para('设 L 为全样本 Q120 与新样本 Q 的差，C 为新样本 Q 与警报切换规则的差。D = L − C。原文要求严格满足 D(20) < 0 且 D(40) > 0。每个电路和长度用整数拒绝次数判断。')
tab(['聚焦动作','CX 严格反转','CZ 严格反转','两族合计','确认方式'],
    [[label,str(xx)+' / 96',str(yy)+' / 96',str(xx+yy)+' / 192',desc]
    for label,k,desc in [('F','F','单项奇偶值'),('J21','first_J21','首基低阶'),('J63','first_J63','首基全部'),('Energy J21','energy_J21','择基低阶'),('Energy J63','energy_J63','择基全部')]
    for xx,yy in [(int(rev.loc['chain',k]['strict']),int(rev.loc['ladder',k]['strict']))]],[110,98,98,90,109],9.9,27)
head('为什么 20 对时的损失排序会变')
tab(['电路','留出成本 L','原选择成本 C','J21 的 C','J63 的 C','J63 的 D'],
    [[tag(f),point(D.loc[f,20,'F'].L),point(D.loc[f,20,'F'].C),point(D.loc[f,20,'first_J21'].C),point(D.loc[f,20,'first_J63'].C),point(D.loc[f,20,'first_J63'].D)] for f in ['chain','ladder']],[56,92,104,83,83,87],9.7,28)
para('单位为百分点。负的 C 表示相对同样留出先导的新样本 Q，切换到聚焦带来净收益。两族在最短先导下都已出现这种情况，原先“选择损失主导”的起点随之改变。')
call('测量基与观测量是两个层次','一个变化可以保持所选 Pauli 奇偶值，却改变同一基的其他边缘或关联。原 F 的不变性标签只描述单项。把它直接用于判断整组读数的价值，会错过可以从同一批制备中提取的信号。')
para('原警报规则并未重新校准。换成 J63 后，该切换策略相对 Q120 的增益从 −1.67 到 +3.29 点。第 1 页的稳定反例使用先导选基、随后始终执行联合检验。两者应分开解读。',9.9,16.9,7,muted)
end(4)
title(5,'INFERENCE','上界约束的是哪些选择器','基准是使用 120 对输入的全样本二次检验 Q120。所有执行路线均耗费 72,000 次制备。')
head('制备预算与测量设置')
para('每对输入在参考臂和候选臂各制备 300 次。先导 m 对在 15 个乘积基各分配 20 次。聚焦确认对每个剩余输入只用一个基。读取更多兼容量不会增加制备次数，也不会改变聚焦路线的设置数。')
tab(['先导对数','确认对数','单基路线设置数','全程广覆盖设置数','每次比较制备数'],[[str(m),str(120-m),f'{2*(15*m+120-m):,}','3,600','72,000'] for m in (20,30,40)],[82,90,114,120,99],9.6,25)
para('设置数以臂、输入和测量基的组合计。同一 m 下，F、J21、J63 的设置成本完全相同。广覆盖路线的设置成本更高。若设备按切换或传输计费，相同制备预算不能保证相同机时。',9.9,16.8,7,muted)
head('为什么增加动作后需要重新估计')
para('固定先导长度，记 H 为先导和可用参考信息，pₐ(H) 为给定这些信息时动作 a 的条件拒绝率。最优的事前选择器取条件功效最高的动作。用仿真平均估计每个条件拒绝率，再取各估计的最大值，会得到一个宽松的上界。'.replace('pₐ(H)','p(a | H)'))
call('条件 Jensen 不等式    /    单位为概率','最优选择收益 = E[max p(a | H)] − P(Q120) ≤ E[max Ybar(a)] − P(Q120)。右侧可以看到未来续样结果。扩大可选动作集合时，最大值不会下降。用新动作替换旧动作时，无此单调关系。')
para('对有偏差的任务，每次先导对应三次后续模拟。固定电路、边、偏差和 m 后，Q 与所选坐标无关，合并三个先导的九次 Q 结果。两种估计都具有所需的条件期望。续样之间可以相关，整条电路是重采样单位。')
para('每个输入对的各坐标共用一个随机符号，保留读数内的相关性。每项的分子是配对差总和的平方，分母是配对差的平方和加 n(n−1) × 1e-6。跨量求和后统一检验。加入 999 个随机符号向量，统计量由大到小排在前 50 位时拒绝。')
para('每族 96 条电路配对重采样 100,000 次。Bonferroni 校正分别用于各预定比较组。区间是给定开发记录的近似置信界，不承诺跨组联合覆盖。',9.7,16.6,7,muted)
end(5)

title(6,'REPLAY','怎样验证六位读出没有改变原来的测量','基准取自 mechanism_qst_20261218 归档。原文和原始分析数据保持原样。')
head('先复原奇偶计数，再补齐条件分布')
para('原 F 只抽取所选 Pauli 量正负结果的计数，并未保存完整六位串。我们依据原种子、输入和角度重建每个臂的正结果数 h。再以该测量基的 Born 概率为权重，在正、负两个子集中分别抽取 h 和 300 − h 个结果。')
para('二项分层与层内条件多项抽样合起来，恰好得到 300 次完整联合测量的多项分布。各坐标共享同一份直方图，保留所有相关性。新六位记录是条件模拟结果，无法把它们认作此前已测得的原始数据。')
head('三层独立检查')
tab(['核验项目','覆盖范围','核验结果'],[
 ['原 F 回放','190,080 条考虑长度与续样的路径','原奇偶检验秩全部一致'],
 ['先导决策','86,400 次选择','首基与 Energy 均已核查'],
 ['Qiskit 独立电路','5,952 个酉矩阵',f'最大差 {audit.max_unitary_error.max():.2e}'],
 ['六位直方图',f'{audit.histogram_checks.sum():,} 份独立回放样本','分层抽样与两种检验秩一致'],
 ['主分析整数复算',f'{ver["entries"]:,} 项数值',f'印刷最大差 {ver["maximum_error"]:.2e}'],
 ['追加对照回放','253,440 个原广覆盖秩','全部一致，另抽查 18,432 个秩'],
 ['追加对照整数复算','1,542 项数值','印刷最大差 4.82e-12']
],[110,210,185],9.7,27)
para('直方图核验覆盖每条电路的六种情况，含无偏差。每种抽取一个匹配路径，核对三个先导长度，对选到同一基的两种策略只核一次。完整复现所需的决策、检验秩、种子和抽样代码随包提供。',9.7,16.7,8,muted)
head('证据边界')
para('这次检验沿用已评估的两族六比特电路、五类等权变化与理想读出。在生成新读数前固定了分析方案和选基规则。它是既有电路上的独立计算与配对扩展，无法代替新电路族或硬件上的外部验证。')
para('复核入口为 PLAN.md、README.md、audit_summary.csv 与 results 目录。完整归档附 SHA-256 清单。',9.7,16.7,6,muted)
end(6)
p.save()
tmp=R/'tmp/pdfs'
tmp.mkdir(parents=True,exist_ok=True)
subprocess.run(['pdftoppm','-scale-to','1130','-png',str(out),str(tmp/'v')],check=True)
sheet=Image.new('RGB',(3*402,2*574),'#cddde1')
with fitz.open(out) as a:
    assert len(a)==6
    for i,g in enumerate(a):
        full=g.get_text()
        assert '六比特模拟' in full and '�' not in full
        with Image.open(tmp/f'v-{i+1}.png') as b:
            b.thumbnail((398,565));sheet.paste(b,(402*(i%3),574*(i//3)))
sheet.save(tmp/'all.png')
