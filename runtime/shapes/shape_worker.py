"""Resolve neutral correspondence once per layout and cache rings per composed fitting target."""
from pathlib import Path
import json,sys,os,tempfile,hashlib,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
from context_shape import request as r,HOME,ENGINE
sys.path.extend([str(ENGINE),str(ENGINE/'solver-libraries')])
import shape_prototype as prototype
import shape_fit,runtime_v4,shape_export

def cached(path,build):
    if path.is_dir():return
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as root:
        tmp=Path(root)/'stage'
        build(tmp)
        try:tmp.rename(path)
        except FileExistsError:
            if not path.is_dir():raise

def main():
    layout=r['layout']
    if layout not in ('standard','highlander','female'):raise ValueError(layout)
    body=Path(r['body'])
    cached(HOME/'defaults'/layout,lambda dest:subprocess.run(
        [sys.executable,'-I','-B',body.parent/'resolve.py',layout,dest],check=True))
    identity=[layout,body.name,r['matrices'],[json.loads(Path(f).read_text())['sha256'] for f in r['stock'].values()]]
    shape=HOME/hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    cached(shape,lambda dest:prototype.run(layout,body,dest,r['matrices']))
    job=Path(r['output'])
    job.mkdir(parents=True,exist_ok=True)
    if r.get('anchors'):
        import custom_lower
        custom_lower.run(r, shape, HOME/'defaults'/layout, job)
        (job/'result.json').write_text(json.dumps(dict(status='custom-lower', geometryMethod='ring-v4-adaptive')))
        return
    cfg=shape_fit.prepare(shape,job,Path(r['source']))
    cfg['indexMaps']=r.get('indexMaps',[])
    runtime_v4.stage_native=shape_fit.stage
    movement={}
    runtime_v4.run_candidate(cfg,job/'case',movement=movement)
    # Reuse the neutral waist addresses established before the fit. Re-matching
    # against morphed skin fails when Customize+ moves the pelvis.
    import waist_interface
    waist=waist_interface.load_waist(cfg)
    waist_interface.Waist=lambda native,reference:waist
    shape_export.export(shape,job,job/'native',movement)
    (job/'result.json').write_text(json.dumps(dict(status='native-export-payload',
        geometryMethod='ring-v4-adaptive',nativePayload=str(job/'native/payload.json'))))
if __name__=='__main__':main()
