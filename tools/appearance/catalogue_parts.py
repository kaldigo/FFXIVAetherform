"""Keep the catalogue below GitHub's per-file limit; verify before embedding."""
import argparse,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/'assets'
def digest(data):return hashlib.sha256(data).hexdigest()
def split():
    data=(ROOT/'appearance.zip').read_bytes();parts=[]
    for i,start in enumerate(range(0,len(data),64*1024*1024)):
        chunk=data[start:start+64*1024*1024];name=f'appearance.{i:03}.afpart'
        (ROOT/name).write_bytes(chunk);parts.append({'name':name,'size':len(chunk),'sha256':digest(chunk)})
    (ROOT/'appearance-parts.json').write_text(json.dumps({'sha256':digest(data),'size':len(data),'parts':parts},indent=2)+'\n')
def assemble():
    manifest=json.loads((ROOT/'appearance-parts.json').read_text());target=ROOT/'appearance.zip'
    # Always validate all source parts, including when a generated ZIP exists.
    chunks=[]
    for part in manifest['parts']:
        name=part['name']
        if Path(name).name!=name:raise ValueError('Invalid catalogue part path')
        data=(ROOT/name).read_bytes()
        if len(data)!=part['size'] or digest(data)!=part['sha256']:raise ValueError('Corrupt catalogue part: '+name)
        chunks.append(data)
    data=b''.join(chunks)
    if len(data)!=manifest['size'] or digest(data)!=manifest['sha256']:raise ValueError('Catalogue checksum differs')
    if not target.exists() or digest(target.read_bytes())!=manifest['sha256']:
        temporary=target.with_suffix('.assembling');temporary.write_bytes(data);temporary.replace(target)
    print(f'Verified appearance catalogue: {len(data):,} bytes in {len(chunks)} parts.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',action='store_true');a=p.parse_args()
    if a.split:split()
    assemble()
