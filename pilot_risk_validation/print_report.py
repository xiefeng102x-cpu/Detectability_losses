from pathlib import Path
import markdown,fitz,subprocess
from playwright.sync_api import sync_playwright
r=Path(__file__).resolve().parent
name='pilot_risk_ZH'
import base64
styles=(r/'print.css').read_text(encoding='utf8')+'\narticle img{width:100%;margin:6px 0} section:nth-child(1) td:nth-child(n+2),section:nth-child(4) td:nth-child(n+2){white-space:nowrap}section:nth-child(3) table td:not(:first-child){white-space:nowrap}article h1{font-size:1.68em} section:first-child p:nth-child(4){font-size:.85em;color:#526679}'
roles=['KEY FINDINGS','BLINDED DESIGN','RISK DISCRIMINATION','ACTION VALUE','MECHANISM & CHECKS','MANUSCRIPT IMPLICATIONS']
doc='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>先导测量与无效聚焦风险</title><style>'+styles+'</style><body>'
for i,page in enumerate((r/(name+'.md')).read_text(encoding='utf8').split('<!-- sheet -->')):
 h=markdown.markdown(page.strip(),extensions=['tables','sane_lists'])
 doc+=f'<section><header><span>TRACK 1　 /　 FINITE-BUDGET CIRCUIT TESTING</span><span>{roles[i]}</span></header><article>{h}</article><footer><span>独立模拟验证　 /　 先导风险与检出功效　　 2026.12.16</span><b>0{i+1}　 /　06</b></footer></section>'
doc+='</body></html>'
dest=r/'output/pdf'/(name+'.pdf')
dest.parent.mkdir(exist_ok=True,parents=True)
(r/'tmp/pdfs').mkdir(exist_ok=True,parents=True)
with sync_playwright() as pw:
 b=pw.chromium.launch(headless=True,executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',args=['--disable-background-networking','--disable-extensions'])
 p=b.new_page()
 p.emulate_media(media='print')
 p.set_content(doc.replace('figures/risk_and_detection.png','data:image/png;base64,'+base64.b64encode((r/'figures/risk_and_detection.png').read_bytes()).decode()))
 v=p.evaluate("""() => [...document.querySelectorAll("section")].map((s,i)=>{
 let a=s.querySelector("article"),f=s.querySelector("footer"),gap=()=>f.getBoundingClientRect().top-a.getBoundingClientRect().bottom,z=16.6;
 a.style.fontSize=z+"px";while((gap()<33||a.scrollWidth>a.clientWidth+1)&&z>12){z-=.05;a.style.fontSize=z+"px"}
 return [i,z,gap(),a.scrollWidth-a.clientWidth]})""")
 print(v);assert all(row[2]>10 and row[3]<2 for row in v)
 (r/(name+'.html')).write_text(p.content(),encoding='utf8')
 p.pdf(path=str(dest),prefer_css_page_size=True,print_background=True,outline=True,tagged=True)
 screen=b.new_page(viewport={'width':1080,'height':1050})
 error=[]
 screen.on('pageerror',lambda x:error.append(str(x)))
 screen.set_content((r/'figures/interactive.html').read_text(encoding='utf8'))
 for width in [1080,390]:
    screen.set_viewport_size(dict(width=width,height=1040))
    for i,tag in [(0,'74.10%'),(1,'76.13%'),(2,'69.10%')]:
        screen.locator('button').nth(i).click()
        actual=screen.locator('#panels').inner_text()
        assert tag in actual,(tag,actual)
        assert screen.evaluate('document.body.scrollWidth<=window.innerWidth')
    screen.locator('button').first.click()
    if width==1080:screen.screenshot(path=r/'tmp/pdfs/interactive.png',full_page=True)
 assert not error,error
 b.close()
d=fitz.open(dest)
assert len(d)==6 and all(len(x.get_text())>350 and '�' not in x.get_text() for x in d)
print(len(d),sum(len(x.get_links()) for x in d))
subprocess.run(['pdftoppm','-png','-scale-to','980',str(dest),str(r/'tmp/pdfs/check')],check=True)
