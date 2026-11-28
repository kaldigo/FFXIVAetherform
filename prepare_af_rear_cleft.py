"""Build a shallow, curved rear fitting bridge on unchanged AF topology."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import spsolve
from prepare_af_fitting_genital import disk_chart
from tighten_af_genital import bending
from clean_reference import normals
from reference_surface import write_obj
from mesh_crossings import crossing_pairs
from transfer_landmarks import read_points


def bridge(x,left,right,left_slope,right_slope,depth=6.,width=35.):
    """One quartic joins side positions/slopes with a shallow centre dip."""
    a=np.array([[1,-1,1,-1,1],[1,1,1,1,1],[0,1,-2,3,-4],[0,1,2,3,4],[1,0,0,0,0]],float)
    c=np.linalg.solve(a,[left,right,left_slope*width,right_slope*width,(left+right)/2-depth])
    return np.polynomial.polynomial.polyval(np.asarray(x)/width,c)


def run():
    source=Path('outputs/af-fitting-genital-v6');out=Path('outputs/af-rear-cleft-v1');out.mkdir(exist_ok=True)
    path=source/'af-fitting-reference.npz';source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    d=dict(np.load(path));v=d['position'];t=d['triangles'];angle=np.radians(20)
    frame=np.array([[-1.,0,0],[0,np.cos(angle),-np.sin(angle)],[0,-np.sin(angle),-np.cos(angle)]]);origin=np.array([0.,900.,0.])
    box=(abs(v[:,0])<55)&(v[:,1]>825)&(v[:,1]<1010)&(v[:,2]<0)
    chart=disk_chart(v,t,box[t].all(1),frame,origin);ids=chart['vertices'];uv=chart['uv'];lt=chart['triangles'];fixed=chart['fixed'];free=chart['free']
    local=(v-origin)@frame;n=normals(v,t)@frame
    donor=(abs(local[:,0])>25)&(abs(local[:,0])<60)&(n[:,2]>.25)&(v[:,2]<-30)&(v[:,1]>825)&(v[:,1]<1030)
    p=local[donor];g=-n[donor,:2]/n[donor,2,None];guide=[]
    for x,s in uv:
        z=(p[:,1]-s)/22;xx=p[:,0]/35
        w=np.exp(-.5*z*z);sel=w>1e-4;r=np.sqrt(w[sel])
        A=np.column_stack([np.ones(len(p)),xx,z,xx*xx,xx*z,z*z])
        Ax=np.column_stack([np.zeros(len(p)),np.ones(len(p)),np.zeros(len(p)),2*xx,z,np.zeros(len(p))])/35
        c=np.linalg.lstsq(np.r_[A[sel]*r[:,None],4*Ax[sel]*r[:,None]],np.r_[p[sel,2]*r,4*g[sel,0]*r],rcond=None)[0]
        guide.append(bridge(x,c[0]-c[1]+c[3],c[0]+c[1]+c[3],(c[1]-2*c[3])/35,(c[1]+2*c[3])/35))
    guide=np.array(guide);H,mass=bending(uv,lt);residual=np.zeros(len(ids));residual[fixed]=chart['local'][fixed,2]-guide[fixed]
    # A central guide band prevents the original deep crease from dictating
    # the bridge while the retained collar supplies the outer transition.
    central=(abs(uv[:,0])<8)&(uv[:,1]>5)&(uv[:,1]<65);central[fixed]=False
    constrained=np.unique(np.r_[fixed,np.flatnonzero(central)]);relax=np.setdiff1d(np.arange(len(ids)),constrained)
    residual[relax]=spsolve(H[relax][:,relax],-H[relax][:,constrained]@residual[constrained])
    q=v.copy();target=np.column_stack([uv,guide+residual]);q[ids[free]]=target[free]@frame.T+origin
    changed=np.linalg.norm(q-v,axis=1)>1e-9
    old=crossing_pairs(v[t],v[t],self_faces=t);new=crossing_pairs(q[t],q[t],self_faces=t)
    added=set(map(tuple,new))-set(map(tuple,old))
    if added:raise ValueError(f'New self intersections: {len(added)}')
    np.testing.assert_array_equal(q[d['genitalModifiedVertex']],v[d['genitalModifiedVertex']])
    np.testing.assert_array_equal(q[~changed],v[~changed])
    output=dict(d);output.update(position=q,normal=normals(q,t)[t],previousRearPosition=v,rearModifiedVertex=changed,modifiedVertex=d['modifiedVertex']|changed)
    np.savez_compressed(out/'af-fitting-reference.npz',**output)
    write_obj(out/'AF-Fitting-Small-MediumB.obj',q,t,output['normal'],d['uv'],d['group'])
    shutil.copyfile(source/'AF-Fitting.points.json',out/'AF-Fitting.points.json');names,face,bary=read_points(out/'AF-Fitting.points.json')
    np.savez_compressed(out/'af-fitting-landmarks.npz',names=np.array(names),face=face,bary=bary,position=np.einsum('ni,nij->nj',bary,q[t[face]]))
    report=dict(source=path.as_posix(),sourceSha256=source_hash,patchVertices=len(ids),patchFaces=len(lt),fixedCollarVertices=len(fixed),movedVertices=int(changed.sum()),maximumMovementMm=float(np.linalg.norm(q-v,axis=1).max()),newIntersections=len(added),remainingSeamContacts=len(new),genitalExact=True,guideDepthMm=6,guideHalfWidthMm=35,editedMinXYZ=q[changed].min(0).tolist(),editedMaxXYZ=q[changed].max(0).tolist())
    (out/'rear-cleft-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    manifest=json.loads(Path('af-fitting-mesh.json').read_text())
    manifest.update(stage='Accepted front plus shallow rear-cleft bridge trial',status='Rear candidate prepared for review; accepted mesh remains selected',report=(out/'rear-cleft-report.json').as_posix(),note='Native topology retained. Front and outer cheek profile protected. Lower rear transition requires visual review.')
    manifest['artifacts']={p.name:dict(path=p.as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [out/'af-fitting-reference.npz',out/'AF-Fitting-Small-MediumB.obj',out/'AF-Fitting.points.json',out/'af-fitting-landmarks.npz']}
    Path('af-fitting-rear-candidate.json').write_text(json.dumps(manifest,indent=2)+'\n')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==source_hash


if __name__=='__main__':run()

