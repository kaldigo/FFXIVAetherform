"""Round the longitudinal lower rear turn using surrounding end slopes."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from clean_reference import normals
from reference_surface import write_obj
from mesh_crossings import crossing_pairs
from transfer_landmarks import read_points
from review_af_fitting_genital import cut_segments
from taper_af_rear_junction import smoothstep


def turn_guide(s,h,lo=-40.,hi=35.):
    slopes=[]
    for at in (lo,hi):
        selected=abs(s-at)<8
        if selected.sum()<2:raise ValueError('Insufficient endpoint slope evidence')
        slopes.append(float(np.polyfit(s[selected]-at,h[selected],1)[0]))
    return CubicHermiteSpline([lo,hi],np.interp([lo,hi],s,h),slopes),slopes


def run():
    source=Path('outputs/af-rear-cleft-v2');out=Path('outputs/af-rear-cleft-v3');out.mkdir(exist_ok=True)
    path=source/'af-fitting-reference.npz';digest=hashlib.sha256(path.read_bytes()).hexdigest();d=dict(np.load(path));v=d['position'];t=d['triangles']
    a=np.radians(20);frame=np.array([[-1.,0,0],[0,np.cos(a),-np.sin(a)],[0,-np.sin(a),-np.cos(a)]]);origin=np.array([0.,900.,0.]);local=(v-origin)@frame
    sections=cut_segments(local[t],0,.2).reshape(-1,3);sections=sections[(sections[:,1]>-52)&(sections[:,1]<55)&(sections[:,2]>0)];sections=sections[np.argsort(sections[:,1])]
    s,h=sections[:,1],sections[:,2];guide,slopes=turn_guide(s,h);ss=local[:,1]
    weight=(1-smoothstep((abs(local[:,0])-8)/24))*smoothstep((ss+40)/8)*(1-smoothstep((ss-27)/8))
    weight[~d['rearModifiedVertex']]=0
    delta=weight*(guide(ss)-np.interp(ss,s,h));changed=abs(delta)>1e-10
    q=v.copy();q[changed]+=delta[changed,None]*frame[:,2]
    np.testing.assert_array_equal(q[ss>=35],v[ss>=35]);np.testing.assert_array_equal(q[d['genitalModifiedVertex']],v[d['genitalModifiedVertex']])
    before=crossing_pairs(v[t],v[t],self_faces=t);after=crossing_pairs(q[t],q[t],self_faces=t);added=set(map(tuple,after))-set(map(tuple,before))
    if added:raise ValueError(f'Rounded rear turn introduced {len(added)} self-intersections')
    front=np.load('outputs/af-fitting-genital-v6/af-fitting-reference.npz')['position']
    output=dict(d);output.update(position=q,normal=normals(q,t)[t],previousRearPosition=v,rearTurnModifiedVertex=changed,rearModifiedVertex=np.linalg.norm(q-front,axis=1)>1e-9)
    np.savez_compressed(out/'af-fitting-reference.npz',**output);write_obj(out/'AF-Fitting-Small-MediumB.obj',q,t,output['normal'],d['uv'],d['group'])
    shutil.copyfile(source/'AF-Fitting.points.json',out/'AF-Fitting.points.json');names,face,bary=read_points(out/'AF-Fitting.points.json')
    np.savez_compressed(out/'af-fitting-landmarks.npz',names=np.array(names),face=face,bary=bary,position=np.einsum('ni,nij->nj',bary,q[t[face]]))
    report=dict(source=path.as_posix(),sourceSha256=digest,method='Longitudinal cubic Hermite guide between surrounding profile positions and slopes; local smooth transverse falloff',guideLocalSmm=[-40,35],endpointSlopes=slopes,movedVertices=int(changed.sum()),maximumChangeMm=float(abs(delta).max()),upperCleftExact=True,acceptedFrontExact=True,newIntersections=len(added),remainingSeamContacts=len(after))
    (out/'rear-turn-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    manifest=json.loads(Path('af-fitting-mesh.json').read_text());manifest.update(stage='Rounded lower rear-turn candidate',status='Prepared for review; accepted rear v2 remains selected',report=(out/'rear-turn-report.json').as_posix(),note='Upper cleft and accepted front exact. Lower longitudinal turn rounded; native topology unchanged.')
    manifest['artifacts']={p.name:dict(path=p.as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [out/'af-fitting-reference.npz',out/'AF-Fitting-Small-MediumB.obj',out/'AF-Fitting.points.json',out/'af-fitting-landmarks.npz']}
    Path('af-fitting-rear-candidate.json').write_text(json.dumps(manifest,indent=2)+'\n')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest


if __name__=='__main__':run()
