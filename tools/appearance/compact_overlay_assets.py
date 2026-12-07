"""Store lossless compressed ink fields so unused presets stay small on disk."""
import argparse,hashlib,json,struct,zipfile,zlib
from pathlib import Path

def compact(catalogue):
    mapping={};keep={};temporary=catalogue.with_suffix('.compact.zip')
    with zipfile.ZipFile(catalogue) as source,zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as output:
        manifest=json.loads(source.read('appearance.json'));before=after=0
        for name in source.namelist():
            if name=='appearance.json':continue
            data=source.read(name);before+=len(data)
            if data[:4] in [b'AFI1',b'AFR1',b'AFM1']:
                compressed=data[:3]+b'2'+data[4:8]+zlib.compress(data[8:],9)
                assert zlib.decompress(compressed[8:])==data[8:]
                target='data/'+hashlib.sha256(compressed).hexdigest()+Path(name).suffix;mapping[name]=target;data=compressed
            else:target=name
            if target not in keep:output.writestr(target,data);keep[target]=hashlib.sha256(data).hexdigest();after+=len(data)
        def replace(value):
            if isinstance(value,dict):return {k:replace(v) for k,v in value.items()}
            if isinstance(value,list):return [replace(v) for v in value]
            return mapping.get(value,value) if isinstance(value,str) else value
        manifest=replace(manifest);manifest['Hashes']=keep;output.writestr('appearance.json',json.dumps(manifest,indent=2,ensure_ascii=False))
    with zipfile.ZipFile(temporary) as check:assert check.testzip() is None
    temporary.replace(catalogue);print(f'Lossless overlay compaction: extracted assets {before:,} -> {after:,} bytes; archive {catalogue.stat().st_size:,} bytes.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('catalogue',type=Path);compact(parser.parse_args().catalogue)
