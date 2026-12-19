from pathlib import Path
import hashlib,zipfile,subprocess,sys,shutil
r=Path(__file__).resolve().parent
out=r/'release';out.mkdir(exist_ok=True)
paths=[p for p in r.iterdir() if p.suffix in ('.py','.md','.json','.csv') and p.name not in ('SHA256SUMS.txt','notes_controls.md')]
for x in ['base','audit','selection','paths','results','controls','audit_wide']:
    paths.extend(p for p in (r/x).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def listing(paths,d):
    return ''.join(sha(p)+'  '+p.relative_to(d).as_posix()+'\n' for p in sorted(paths))
meta=r/'SHA256SUMS.txt'
meta.write_bytes(listing([p for p in paths if 'base'!=p.relative_to(r).parts[0]],r).encode())
paths.append(meta)
subprocess.run([sys.executable,'-B','verify_package.py'],cwd=r,check=True)
archive=out/'Joint_Readout_Replay.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as f:
    for p in sorted(paths):
        f.write(p,p.relative_to(r).as_posix(),compress_type=(zipfile.ZIP_STORED if p.suffix=='.npz' else zipfile.ZIP_DEFLATED))
with zipfile.ZipFile(archive) as f:
    assert f.testzip() is None and len(f.namelist())==len(paths)
    for p in paths:assert f.read(p.relative_to(r).as_posix())==p.read_bytes()
for p in (r/'output/pdf').glob('*.pdf'):shutil.copyfile(p,out/p.name)
for p in (r/'results').glob('*.csv'):
    if p.name in ('bounds.csv','actions.csv','comparison.csv','wide_bounds.csv'):shutil.copyfile(p,out/p.name)
(out/'SHA256SUMS.txt').write_bytes(listing([p for p in out.iterdir() if p.is_file() and p.name not in ('SHA256SUMS.txt','notes_controls.md')],out).encode())
print(len(paths),'files, verified',archive.stat().st_size)
