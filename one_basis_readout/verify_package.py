"""Verify all delivered evidence before rebuilding anything."""
from pathlib import Path
from hashlib import sha256
import json,csv
r=Path(__file__).resolve().parent
def digest(p):return sha256(p.read_bytes()).hexdigest()
def check():
    for rel in ['base','']:
        root=r/rel
        manifest=(root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
        for x in manifest:
            a,p=x.split('  ',1);assert digest(root/p)==a,p
        print(rel or 'extension',len(manifest),'files verified')
    z=json.loads((r/'setup.json').read_bytes())
    assert all(digest(r/p)==a for p,a in z.items())
    assert digest(r/'setup.json')=='36c417d31e3755df2cf05554540279a6282305e856c41dfc72ac28025573cea6'
    for k,e in [('paths','csv'),('paths','npz'),('selection','csv'),('audit','json'),('controls','csv'),('audit_wide','json')]:
        assert len(list((r/k).glob('*.'+e)))==192
    with (r/'audit_summary.csv').open() as f:t=list(csv.DictReader(f))
    assert len(t)==192 and sum(int(x['ranks']) for x in t)==190080
    assert sum(int(x['unequal_resampled_strata']) for x in t)==0
    assert all(digest(r/k)==a for k,a in json.loads((r/'control_lock.json').read_text()).items())
    with (r/'audit_wide.csv').open() as f:t=list(csv.DictReader(f))
    assert len(t)==192 and sum(int(x['ranks_all']) for x in t)==253440 and sum(int(x['ranks_reconstructed']) for x in t)==18432
    print('Selection lock, circuit counts and audit records verified.')
if __name__=='__main__':check()
