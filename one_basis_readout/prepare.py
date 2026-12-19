from pathlib import Path
import hashlib,zipfile,sys
r=Path(__file__).resolve().parent
d=r/'base'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unpack():
    archive=Path(sys.argv[1]) if len(sys.argv)>1 else r.parent/'mechanism_qst_20261218/release/QST_Mechanism_Analysis.zip'
    assert sha(archive)=='7e280d22366004ce78ea61d4578a1c4b31b5d1ffed11e914b3af290b5b6c21dc'
    with zipfile.ZipFile(archive) as z:z.extractall(d)
    manifest=(d/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
    for x in manifest:
        a,p=x.split('  ',1);assert sha(d/p)==a
    print(len(manifest),'original hashes verified')
if __name__=='__main__':unpack()
