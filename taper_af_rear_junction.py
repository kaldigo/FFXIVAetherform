"""Narrow the lower rear bridge shoulders while preserving the main cleft."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
from clean_reference import normals
from mesh_crossings import crossing_pairs
from reference_surface import write_obj
from transfer_landmarks import read_points


def smoothstep(x):
    x=np.clip(x,0.,1.)
    return x*x*x*(10+x*(-15+6*x))


def taper_weight(u,s):
    """C2 compact taper: central strip and main cleft stay exact."""
    lateral=smoothstep((np.abs(u)-9)/18)
    lower=smoothstep((s+48)/18)
    upper=1-smoothstep((s+16)/21)
    return .55*lateral*lower*upper


def run():
    source=Path('outputs/af-rear-cleft-v1');out=Path('outputs/af-rear-cleft-v2');out.mkdir(exist_ok=True)
    source_path=source/'af-fitting-reference.npz';digest=hashlib.sha256(source_path.read_bytes()).hexdigest()
    d=dict(np.load(source_path));front=np.load('outputs/af-fitting-genital-v6/af-fitting-reference.npz')['position'];v=d['position'];t=d['triangles']
    angle=np.radians(20);frame=np.array([[-1.,0,0],[0,np.cos(angle),-np.sin(angle)],[0,-np.sin(angle),-np.cos(angle)]]);origin=np.array([0.,900.,0.])
    local=(v-origin)@frame;old=(front-origin)@frame
    weight=taper_weight(local[:,0],local[:,1]);weight[~d['rearModifiedVertex']]=0
    delta=-weight*(local[:,2]-old[:,2]);changed=np.abs(delta)>1e-10
    q=v.copy();q[changed]+=delta[changed,None]*frame[:,2]
    main=local[:,1]>=5
    np.testing.assert_array_equal(q[main],v[main]);np.testing.assert_array_equal(q[d['genitalModifiedVertex']],v[d['genitalModifiedVertex']])
    before=crossing_pairs(v[t],v[t],self_faces=t);after=crossing_pairs(q[t],q[t],self_faces=t)
    added=set(map(tuple,after))-set(map(tuple,before))
    if added:raise ValueError(f'Taper introduced {len(added)} intersection pairs')
    output=dict(d);output.update(position=q,normal=normals(q,t)[t],previousRearPosition=v,rearModifiedVertex=np.linalg.norm(q-front,axis=1)>1e-9,rearTaperModifiedVertex=changed)
    np.savez_compressed(out/'af-fitting-reference.npz',**output);write_obj(out/'AF-Fitting-Small-MediumB.obj',q,t,output['normal'],d['uv'],d['group'])
    shutil.copyfile(source/'AF-Fitting.points.json',out/'AF-Fitting.points.json');names,face,bary=read_points(out/'AF-Fitting.points.json')
    np.savez_compressed(out/'af-fitting-landmarks.npz',names=np.array(names),face=face,bary=bary,position=np.einsum('ni,nij->nj',bary,q[t[face]]))
    report=dict(source=source_path.as_posix(),sourceSha256=digest,method='Localized C2 taper of lower shoulder height toward the retained body; no change to chart coordinates, centre strip or main bridge',movedVertices=int(changed.sum()),maximumChangeMm=float(abs(delta).max()),mainCleftPositionsExact=True,centreStripHalfWidthMm=9,maximumShoulderReductionFraction=.55,mainCleftStartsLocalSmm=5,newIntersections=len(added),remainingOriginalSeamContacts=len(after),editedMinXYZ=q[changed].min(0).tolist(),editedMaxXYZ=q[changed].max(0).tolist())
    (out/'rear-taper-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    manifest=json.loads(Path('af-fitting-rear-candidate.json').read_text());manifest.update(stage='Accepted front plus rear bridge with tapered lower junction',report=(out/'rear-taper-report.json').as_posix(),note='Main bridge and centre strip retain v1 positions. Lower shoulders taper inward. Native topology and accepted front protected.')
    manifest['artifacts']={p.name:dict(path=p.as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [out/'af-fitting-reference.npz',out/'AF-Fitting-Small-MediumB.obj',out/'AF-Fitting.points.json',out/'af-fitting-landmarks.npz']}
    archive=Path('af-fitting-rear-candidate-v1.json')
    if not archive.exists():shutil.copyfile('af-fitting-rear-candidate.json',archive)
    Path('af-fitting-rear-candidate.json').write_text(json.dumps(manifest,indent=2)+'\n')
    assert hashlib.sha256(source_path.read_bytes()).hexdigest()==digest


if __name__=='__main__':run()
