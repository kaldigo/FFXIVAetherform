"""Rebuild only the shader in a catalogue using its verified native source."""
import argparse,hashlib,json,zipfile
from pathlib import Path
from build_shader import build

def refresh(catalogue,source):
    native=source.read_bytes()
    with zipfile.ZipFile(catalogue) as original:
        manifest=json.loads(original.read('appearance.json'))
        assert hashlib.sha256(native).hexdigest()==manifest['ShaderSourceHash'], 'Native shader source differs'
        shader,report,_=build(native)
        previous=manifest['Shader'];name='data/'+hashlib.sha256(shader).hexdigest()+'.shpk'
        manifest['Shader']=name;manifest['Hashes'].pop(previous)
        manifest['Hashes'][name]=hashlib.sha256(shader).hexdigest()
        manifest.update({key:report[key] for key in ['Parameters','Sampler','PaletteSamplers','PatchedVariants']})
        temporary=catalogue.with_suffix('.shader.zip')
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as output:
            for entry in original.infolist():
                if entry.filename not in [previous,'appearance.json']:output.writestr(entry,original.read(entry.filename))
            output.writestr(name,shader)
            output.writestr('appearance.json',json.dumps(manifest,indent=2,ensure_ascii=False))
    with zipfile.ZipFile(temporary) as check:assert check.testzip() is None
    temporary.replace(catalogue);print(json.dumps(report))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('catalogue',type=Path);parser.add_argument('native',type=Path)
    args=parser.parse_args();refresh(args.catalogue,args.native)
