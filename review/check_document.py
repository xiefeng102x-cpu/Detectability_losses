"""Paired manuscript/SI cross-check, citation counts, selected quantities, copyediting flags."""
from pathlib import Path
import re,csv,hashlib
import numpy as np
import pandas as pd
import sys
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'author_revision' if '--candidate' in sys.argv else BASE
OUT=BASE/'review'
if ROOT!=BASE:
    OUT=OUT/'candidate'
    OUT.mkdir(exist_ok=True)
def read(path): return (ROOT/path).read_text(encoding='utf-8')
def write(name,rows):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
manual=[]
labels={}
sections=set()
cited=set()
refs=[]
texts={}
for file in ('main','supplement'):
    a=read('work/build/'+file+'.aux')
    labels[file]=dict(re.findall(r'\\newlabel\{(.*?)\}\{\{(.*?)\}',a))
    sections.update(('Section' if typ=='subsection' else typ.title(),n) for typ,n in re.findall(r'\\contentsline \{(\w+)\}\{\\numberline \{([^}]+)\}',a))
    sections.update(('Proposition',v) for k,v in labels[file].items() if k.startswith('prop:'))
    sections.update(('Eq',v) for k,v in labels[file].items() if k.startswith('eq:'))
    texts[file]=read(file+'.tex').splitlines()
numeric=[]
sentences=[]
for file,lines in texts.items():
    for num,line in enumerate(lines,1):
        where=f'{file}.tex:{num}'
        for word in re.findall(r'\\cite\{([^}]+)\}',line):
            cited.update(word.split(','))
        for typ,key in re.findall(r'\\(ref|eqref)\{(.*?)\}',line):
            refs.append(dict(loc=where,kind=typ,token=key,target=labels[file].get(key,''),passed=key in labels[file]))
        for typ,s in re.findall(r'\b(Sections?|Tables?|Proposition|Eqs?\.|Figures?)\s*[~ ]\s*(\(?S?\d+(?:\.\d+)?\)?(?:(?: and |--|, )\(?S?\d+(?:\.\d+)?\)?)*)',line):
            kind=typ.rstrip('.').rstrip('s')
            for key in re.findall(r'S?\d+(?:\.\d+)?',s):
                refs.append(dict(loc=where,kind=kind,token=s,target=key,passed=(kind,key) in sections))
        if re.search(r'\d',line) and len(line)>30:
            numeric.append(dict(loc=where,excerpt=line))
        if len(line)<45 or not re.search('[a-zA-Z]{4}',line): continue
        x=re.sub(r'\\\(.*?\\\)',' M ',line)
        x=re.sub(r'\\(?:cite|label|ref|eqref)\{.*?\}',' X ',x)
        x=re.sub(r'\\(?:starttab|fig)\{.*?\\textbf\{','',x)
        x=re.sub(r'\b(Fig|Eq|Eqs|Phys|Rev|Lett|al)\.',r'\1',x)
        for v in re.split(r'[.?!](?=\s|$)',x):
            n=len([a for a in re.split(r'[\s~]+',v) if re.search('[a-zA-Z0-9]',a)])
            if n>=5: sentences.append(dict(loc=where,words=n,sentence=v))
write('references_checked',refs)
write('numeric_sources',numeric)
write('style_checked',sentences)
print('references',len(refs),'exceptions',[r for r in refs if not r['passed']])
bib=set(re.findall(r'@\w+\{([^,]+),',read('related.bib')+read('references.bib')))
assert not (cited-bib)
print('distinct bibliography keys',len(cited),'unused',bib-cited,'words',max(s['words'] for s in sentences))
print('long',[(s['loc'],s['words']) for s in sentences if s['words']>30])
def loc(f,phrase):
    return next(f'{f}:{n}' for n,t in enumerate(texts[f],1) if phrase in t)
def pos(f,phrase,idx=0):
    return [f'{f}:{n}' for n,t in enumerate(texts[f],1) if phrase in t][idx]
registry=[]
def add(key,source,values,context):
    registry.append({'quantity':key,'locations':source,'reported':values,'assessment':context})
add('Compilation: singles -> pairs',loc('main','adding pair')+' / '+loc('main','353 of')+' / S2 compilation B=50','49.0%,96.3% / 353,693 of 720 / 0.490,0.963','Same comparison, rounded')
add('Fitting and validation',loc('main','16 six')+' / '+pos('main','16 six',1)+' / S10.1','16+20+20','56 total, 40 validation')
add('Internal Brier',loc('main','0.245')+' / '+pos('main','0.245',1)+' / S9 internal 72','0.245 -> 0.161','One outcome: rejection by focus')
add('Internal detection',loc('main','59.5')+' / '+pos('main','59.5',1)+' / T3 / S10','59.5%,71.2% / 1071,1282 of 1800','1,800 alternatives. S10 excludes null and omission for pooling')
add('Transfer detection',loc('main','0.829')+' / T3 / S10','0.829 vs 0.952','Transfer only, separate from 0.595 vs 0.712')
add('Control size',loc('main','0.053')+' / S10 / S11','0.053 adaptive vs 0.042 Q','360 null comparisons, distinct from five-shift pool')
add('Drift-only rejection at B=200','S2 drift augmented / S3 raw unequal / Fig. 2 / '+loc('main','93.9'),'0.947 vs 0.939','Independent trials explicitly labelled in S4.4 (b)')
add('Compilation only, B=50','S2 augmented / S3 raw equal','0.963 vs 0.950','Independent trials explicitly labelled in S4.4 (b)')
add('XXZ readout model','S3 unequal / S8 mask+cross / '+loc('main','69.6'),'0.056 vs 0.040','Symmetric vs asymmetric (a)')
add('Effective hit counts','T1 / S5 / '+loc('main','109 with'),'G=944, minimum hits=109','distinct settings vs usable shots')
add('Same-coordinate pilot cost',loc('main','78.9')+' / S13 / S14','1420/1800','Zero gaps count as no strict improvement')
add('Sign agreement',loc('main','89.5')+' / S13 / S14 / Fig.5','1283/1433','Zero gaps excluded')
add('Budget triage',loc('main','822 of')+' / S12 / '+loc('supplement','745 of'),'745/822 or 745/1800','Selected and all denominators explicitly distinguished (a)')
add('Brier, nine-feature comparison','S9 / S15 / '+loc('main','variance features'),'0.161 vs 0.1642','Post hoc model variants (a)')
add('Pilot classification and confirmation','S8 / S9','0.904 vs 0.841','Input-shift class AUC vs rejection-prediction AUC (a)')
add('Prediction settings','S10.1 / S5 / '+loc('main','site 1') if any('site 1' in x for x in texts['main']) else 'S10.1 / S5 / §9','origins 0,2,4 vs 1,3,5','Different experiments and fitted models (a)')
add('Two types of quadratic statistic','§9 / §10 / S10.2','Full-budget Q vs selected directional test','Different statistics and number of rows, as stated in §11')
add('P0 120 versus 80 rows',loc('main','72.9')+' / T4','0.7289, 0.6306, 0.6556','Post hoc, new stream 80521. See p0_checked.csv')
add('Null extension',loc('main','175 of')+' / S16','30/360, 175/3600','Separate stream 80522, same fits. Not pooled.')
add('Oracle',loc('main','388 of')+' / T4 / S13','388/1800, 0.966, 0.985','512 simulated inputs, alternative and sign available')
write('canonical_registry',registry)
a=pd.concat([pd.read_csv(f) for f in (BASE/'study').glob('*_1*.csv') if (f.stem.startswith('test_') or f.stem.startswith('stress_'))])
assert len(a)==15120
main=a[~a.case.isin(['clean','omit'])]
d=main.assign(delta=((main.adaptive<=.05).astype(int)-(main.quad<=.05).astype(int))).groupby(['cohort','T','seed']).delta.mean()
print('Fit counts by budget',d.groupby(level=[0,1]).agg(['min','max',lambda a:(a>0).sum(),lambda a:(a==0).sum()]))
d.to_csv(OUT/'adaptive_minus_fixed_by_fit.csv')
for key in ['main.tex','supplement.tex','output/pdf/main.pdf','output/pdf/supplement.pdf']:
    print(key,hashlib.sha256((ROOT/key).read_bytes()).hexdigest())
