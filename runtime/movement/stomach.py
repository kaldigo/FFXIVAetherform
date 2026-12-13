"""Opt-in female stomach weights for resolved Shape v1 meshes. No file overwrites."""
from pathlib import Path
import numpy as np, hashlib,json
HOME=Path(__file__).resolve().parent
def apply(mesh,mode='Derived'):
    if mode not in ('Gentle','Derived','Off'):raise ValueError(mode)
    if mode=='Off':return dict(mesh)
    m=dict(mesh)
    tri=np.asarray(m['triangles'],dtype='<i4')
    if hashlib.sha256(tri.tobytes()).hexdigest()!=json.loads((HOME/'manifest.json').read_text())['triangleSHA256']:
        raise ValueError('Requires female v1 topology')
    with np.load(HOME/'stomach.npz') as bank:
        add=bank['weights']*(.5 if mode=='Gentle' else 1.)
        names=list(bank['bones'])
    if any(n in m['bones'] for n in names):raise ValueError('Already has stomach weights')
    w=m['weights'].astype(float)
    ids=np.flatnonzero(add.sum(1)>0)
    # Keep the new influences and proportionally redistribute remaining mass.
    for n in [1,2]:
        part=ids[(add[ids]>0).sum(1)==n]
        if not len(part):continue
        a=w[part].copy()
        drop=np.argsort(-a,axis=1,kind='stable')[:,8-n:]
        np.put_along_axis(a,drop,0,axis=1)
        w[part]=a*((1-add[part].sum(1))/a.sum(1))[:,None]
    m['bones']=np.array([*m['bones'],*names])
    m['weights']=np.column_stack((w,add))
    assert np.allclose(m['weights'].sum(1),1,atol=1e-5) and (m['weights']>0).sum(1).max()<=8
    return m
if __name__=='__main__':
    import sys,shutil
    src,dst=map(Path,sys.argv[1:3])
    mode=sys.argv[3]
    dst.mkdir(parents=True,exist_ok=False)
    for name in ['body.npz','fitting.npz']:
        with np.load(src/name) as z:np.savez_compressed(dst/name,**apply(z,mode))
    (dst/'stomach-mode.json').write_text(json.dumps(dict(mode=mode)))
    for name in ['selection.json','attachment.npz']:
        if (src/name).exists():shutil.copyfile(src/name,dst/name)
