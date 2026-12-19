"""One entry point for the companion data and code archive."""
import os,sys,subprocess,hashlib
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
base=Path(__file__).resolve().parent
os.chdir(base)
def run(name,*args):
    print('Running',name,flush=True)
    subprocess.run([sys.executable,'-B',name+'.py',*args],check=True)
def verify():
    for i,line in enumerate(Path('SHA256SUMS.txt').read_text(encoding='utf8').splitlines(),1):
        h,n=line.split('  ',1)
        with open(n,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,n
    print('Verified',i,'files',flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without optimisation')
    mode=sys.argv[1] if len(sys.argv)>1 else 'verify'
    if mode=='verify':verify()
    elif mode=='results':
        Path('results').mkdir(exist_ok=True)
        for stage in ['structural','estimate','readout','upper','dual_size','historical','sensitivity','tables','figures']:run(stage)
    elif mode=='shots':run('measure',*sys.argv[2:])
    elif mode=='operators':run('operator_check')
    else:raise SystemExit('Choose verify, results, shots or operators')
