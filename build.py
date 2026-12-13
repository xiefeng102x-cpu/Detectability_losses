"""Compile in an isolated staging directory. Only the two resulting PDFs are published locally."""
from pathlib import Path
import shutil,subprocess,sys
root=Path(__file__).resolve().parent
build=root/'work'/'build'
dest=root/'output'/'pdf'
for d in (build,dest):
    d.mkdir(parents=True,exist_ok=True)
for pattern in ('*.tex','*.bib','figures/*.pdf','tables/*.tex'):
    for file in root.glob(pattern):
        out=build/file.relative_to(root)
        out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(file,out)
for paper in sys.argv[1:] or ['main','supplement']:
    assert paper in ['main','supplement']
    def cmd(*args):
        res=subprocess.run(args,cwd=build,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if res.returncode:
            print(res.stdout.decode(errors='replace')[-2500:])
            raise SystemExit(res.returncode)
    def run():
        cmd('pdflatex','-interaction=nonstopmode','-halt-on-error','-file-line-error',paper+'.tex')
    run()
    if r'\bibliography{' in (build/(paper+'.tex')).read_text(encoding='utf-8'): cmd('bibtex',paper)
    run()
    run()
    log=(build/(paper+'.log')).read_text(errors='replace')
    for line in log.splitlines():
        if any(s in line for s in ('Overfull','undefined','Warning:','Output written','multiply defined')): print(line)
    shutil.copyfile(build/(paper+'.pdf'),dest/(paper+'.pdf'))

