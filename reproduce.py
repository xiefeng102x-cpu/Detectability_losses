"""Run from the archive root. Simulations go into separate directories by default."""
import argparse,os,subprocess,sys,shutil,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
env=os.environ.copy()
env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
           NUMBA_NUM_THREADS='2',QISKIT_NUM_PROCS='1',RAYON_NUM_THREADS='2',
           PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
env.pop('REPLAY',None)
def execute(base,name):
    print('Running',name,flush=True)
    subprocess.run([sys.executable,'-B',str(base/'code'/(name+'.py'))],check=True,env=env,cwd=base)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['report','replay','fresh','verify'])
    args=p.parse_args()
    if args.mode=='verify':
        checked,skipped=0,0
        for line in (root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
            digest,filename=line.split('  ',1)
            path=root/filename
            if not path.exists() and filename.endswith(('.tex','.bib','style.tex')):
                skipped+=1
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(filename)
            checked+=1
        print(f'Verified {checked} archive file hashes ({skipped} manuscript TeX/Bib files excluded in code-only repo).')
        return
    base=root
    if args.mode!='report':
        base=root/'work'/('run_'+args.mode)
        (base/'data').mkdir(parents=True,exist_ok=True)
        shutil.copytree(root/'code',base/'code',dirs_exist_ok=True)
        if args.mode=='replay':
            for file in (root/'data').glob('*.json'):
                if file.name!='pilot.json': shutil.copyfile(file,base/'data'/file.name)
            env['REPLAY']='1'
        else:
            execute(base,'cover_search')
        for name in ['vqc','derand','moments','vqe','match','pilot']:
            execute(base,name)
    for name in ['checks','analysis','figures']: execute(base,name)
    if base!=root:
        compare=list((root/'data').glob('*.csv'))+[root/'data'/'pilot.json']
        diff=[f.name for f in compare if f.read_bytes()!=(base/'data'/f.name).read_bytes()]
        print('Byte-identical ledgers and pilot summary',len(compare)-len(diff),'of',len(compare))
        if diff:
            print('Different files:',diff)
            if args.mode=='replay': raise SystemExit(1)
if __name__=='__main__': main()

