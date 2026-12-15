"""Regenerate the charged-pilot extension in an isolated subfolder, or reanalyze in place."""
import os,sys,shutil,subprocess,argparse,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
env=os.environ.copy()
env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
           NUMBA_NUM_THREADS='2',QISKIT_NUM_PROCS='1',RAYON_NUM_THREADS='2',
           PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
env.pop('STUDY_REPLAY',None)
def run(base,key,*extra):
    print('Run',key,*extra,flush=True)
    subprocess.run([sys.executable,'-B',str(base/'code'/(key+'.py')),*extra],check=True,env=env,cwd=base)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['report','replay','fresh'])
    mode=parser.parse_args().mode
    base=root
    if mode!='report':
        base=root/'work'/('predict_'+mode)
        (base/'study').mkdir(parents=True,exist_ok=True)
        for name in ('code','data'):
            shutil.copytree(root/name,base/name,dirs_exist_ok=True)
        shutil.copyfile(root/'PLAN.md',base/'PLAN.md')
        if mode=='replay':
            env['STUDY_REPLAY']='1'
            for pattern in ('angles_*.json','rho_*.npz'):
                for p in (root/'study').glob(pattern):
                    shutil.copyfile(p,base/'study'/p.name)
        for task in ('dev','freeze','validate'):
            run(base,'prospective',task)
        run(base,'interface')
        run(base,'selection')
    run(base,'forecast_report')
    run(base,'forecast_figures')
    run(base,'robustness')
    if (base/'review'/'selection_report.py').exists():
        subprocess.run([sys.executable,'-B',str(base/'review'/'selection_report.py')],check=True,env=env,cwd=base)
    if mode!='report':
        files=list((root/'study').glob('*.csv'))+[root/'study'/'frozen.json']
        mismatch=[f.name for f in files if f.read_bytes()!=(base/'study'/f.name).read_bytes()]
        print('Byte-identical files',len(files)-len(mismatch),'of',len(files),flush=True)
        if mismatch:
            print('Numerical differences',mismatch)
            if mode=='replay': raise SystemExit(1)

if __name__=='__main__': main()

