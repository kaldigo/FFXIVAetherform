"""Check catalogue integrity and reconstruct every model against the accepted pack."""
import argparse, hashlib, json, struct, zipfile
from pathlib import Path

def apply(source, patch):
    assert patch[:4]==b'AFP1';size=struct.unpack_from('<i',patch,4)[0];p=8;out=bytearray()
    while len(out)<size:
        kind=patch[p];count=struct.unpack_from('<i',patch,p+1)[0];p+=5
        assert 0<count<=size-len(out)
        if kind==0:
            offset=struct.unpack_from('<i',patch,p)[0];p+=4;assert 0<=offset<=len(source)-count;out.extend(source[offset:offset+count])
        else:
            assert kind==1;out.extend(patch[p:p+count]);p+=count
    assert p==len(patch) and len(out)==size;return bytes(out)

def validate(archive, raw, accepted):
    sha=lambda b:hashlib.sha256(b).hexdigest()
    with zipfile.ZipFile(archive) as z,zipfile.ZipFile(accepted) as tuft:
        m=json.loads(z.read('appearance.json'));tm=json.loads(tuft.read('meta.json'))
        assert z.testzip() is None and set(z.namelist())==set(m['Hashes'])|{'appearance.json'}
        for path,expected in m['Hashes'].items():assert sha(z.read(path))==expected,path
        assert sha((raw/'shader/sm5/shpk/skin.shpk').read_bytes())==m['ShaderSourceHash']
        for path,r in m['Models'].items():
            source=(raw/path).read_bytes();assert sha(source)==r['SourceHash'];result=apply(source,z.read(r['Patch']))
            assert sha(result)==r['ResultHash'];assert result==tuft.read(tm['DefaultData']['Files'][path].replace('\\','/')),path
        assert not any('/obj/hair/' in path or '/obj/face/' in path for path in z.namelist())
        assert not any(path.endswith('.mdl') for path in z.namelist() if path in {r['Patch'] for r in m['Models'].values()})
        assert not any('human.pbd' in path for path in m['Tails']|m['ReplacementEars'])
        assert all('/obj/tail/' in path or 'tail_' in path for path in m['Tails'])
        print(f"Verified {len(m['Hashes'])} asset hashes and all {len(m['Models'])} model recipes against accepted Aethertuft output; tails are isolated; no deformation-file replacement.")

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('raw',type=Path);p.add_argument('accepted',type=Path);a=p.parse_args();validate(a.archive,a.raw,a.accepted)
