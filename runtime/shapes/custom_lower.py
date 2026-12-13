"""Transfer an authored AF lower-body reference inside the composed V4 shape job."""
import json
from pathlib import Path
from waist_interface import boundary
from compare_af_bases import closest_surface

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import eye,coo_matrix
from scipy.sparse.linalg import spsolve
def transfer(x,y,v,radius=40,ridge=.001):
    tree=cKDTree(x)
    def kernel(pts):
        links=cKDTree(pts).sparse_distance_matrix(tree,radius,output_type='coo_matrix')
        r=links.data/radius
        return coo_matrix(((1-r)**4*(1+4*r),(links.row,links.col)),shape=links.shape).tocsc()
 # Continue coarse motion outside the hull. Compact residuals interpolate fine shape changes.
    scale=70
    def broad(pts):
        d,j=tree.query(pts,64)
        w=np.maximum(1-d/np.maximum(d[:,-1,None],1),0)**2
        return np.einsum('ij,ijk->ik',w,(y-x)[j])/w.sum(1)[:,None]
    c=spsolve(kernel(x)+eye(len(x),format='csc')*ridge,y-x-broad(x))
    def deform(q):
        return q+broad(q)+kernel(q)@c
    z=deform(v);J=np.stack([(deform(v+e*.05)-z)/.05 for e in np.eye(3)],axis=1)
    print('det range',np.percentile(np.linalg.det(J),[0,1,50,99,100]),flush=True)
    return z,J

import numpy as np
from mesh_crossings import crossing_pairs
from v4_ring_contact import strict_crossing
from waist_interface import weld
def cross(p,t,label):
    q=p[t];i,j=crossing_pairs(q,q,self_faces=label[t]).T
    sel=strict_crossing(q[i],q[j])
    return set(zip(i[sel],j[sel]))
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)
def guard(v,new,t,ta,lock):
    ids=weld(v,.001)
    # Work only on joined position groups, sharing all adjustments across coincident corners.
    base=ids.copy()
    for i in range(3):base=base[base]
    allowed=[cross(v,t,ids),cross(v,ta,ids)]
    print('inherited',list(map(len,allowed)),flush=True)
    fixed=np.zeros(len(v),bool);fixed[base[lock]]=True
    shift=np.zeros_like(v)
    def conditions(q):
        e=np.roll(q,-1,axis=1)-q;n=np.cross(e[:,0],e[:,1])
        return e,n
    src=[conditions(v[r])[1] for r in (t,ta)]
    for outer in range(12):
        p=new+shift[base]
        entries=[]
        for j,tr in enumerate((t,ta)):
            q=p[tr];e,n=conditions(q);n0=src[j]
            limit=np.maximum(.12*np.linalg.norm(n0,axis=1),.00065*np.linalg.norm(e,axis=2).max(1))
            bad=np.flatnonzero((n*unit(n0)).sum(1)<limit)
            hits=cross(p,tr,ids)
            pairs=sorted(hits-allowed[j])
            print('guard',outer,j,len(bad),len(hits),len(pairs),flush=True)
            for k in bad:entries.append(('flip',base[tr[k]],unit(n0[k]),limit[k]*1.5))
            for left,right in pairs:
    # Choose a separating axis from the original pair, favouring the smallest correction.
                a,b=tr[left],tr[right]
                ax=[]
                for u in [v,p]:
                    ex=u[a]-np.roll(u[a],-1,axis=0);ey=u[b]-np.roll(u[b],-1,axis=0)
                    ax.extend([np.cross(ex[0],ex[1]),np.cross(ey[0],ey[1])])
                    ax.extend(np.cross(ex[:,None],ey[None]).reshape(-1,3))
                ax=unit(np.asarray(ax));ax=np.vstack([ax,-ax])
                sep=(v[b]@ax.T).min(0)-(v[a]@ax.T).max(0)
                curr=(p[b]@ax.T).min(0)-(p[a]@ax.T).max(0)
                valid=(sep>=-1e-6)&(np.linalg.norm(ax,axis=1)>.99)
                if not valid.any():continue
                ii=np.argmax(np.where(valid,curr+np.minimum(.03,sep),-1e8))
                entries.append(('cross',base[np.r_[a,b]],ax[ii],.009))
        if not entries:break
        for _ in range(8):
            for mode,ind,normal,limit in entries:
                q=new[ind]+shift[ind]
                if mode=='flip':
                    current=np.cross(q[1]-q[0],q[2]-q[0])@normal
                    grad=np.cross(np.roll(q,-1,axis=0)-np.roll(q,1,axis=0),normal)
                else:
                    av=q[:3]@normal;bv=q[3:]@normal
                    current=bv.min()-av.max()
                    grad=np.zeros((6,3));grad[av.argmax()]=-normal;grad[bv.argmin()+3]=normal
                if current>=limit:continue
                grad[fixed[ind]]=0
                shift[ind]+=grad*min(.3,(limit-current)/max(1.e-12,(grad*grad).sum()))
    print('guard changed',np.sum(np.linalg.norm(shift,axis=1)>0),'max',np.linalg.norm(shift,axis=1).max(),flush=True)
    return new+shift[base]


def run(request, shape, neutral, root):
    # Use the actual composed target, including its Customize+ transform.
    a = dict(np.load(shape/'body.npz'))
    base = dict(np.load(neutral/'body.npz'))
    g = np.load(shape/'fitting-body.npz')['group']
    idx = a['triangles'][g=='legs']
    target = a['positions'][idx]
    lab = weld(base['positions'])
    edges = set(map(tuple,boundary(base['triangles'][g=='top'],lab)[0]))
    edges &= set(map(tuple,boundary(idx,lab)[0]))
    ids = np.unique(np.array(list(edges)))
    if not len(ids):
        raise ValueError('No shared AF waist')
    choices = []
    for index, ref in enumerate(request['anchors']):
        path = root.parent/ref['key']
        data = dict(np.load(path.with_suffix('.npz')))
        if str(data['mesh']) != ref['mesh']:
            continue
        p, f = data['positions'].astype(float), data['triangles']
        if f.shape != idx.shape or np.max(abs(data['uv'][f]-a['uv'][idx])) > 1e-5:
            continue
        delta = (p[f]-target)[p[f][:,:,1]>750]
        choices.append((np.mean(delta**2),index,p,f))
    if not choices:
        raise ValueError('No compatible AF custom anchor')
    _,index,p,f = min(choices,key=lambda row:row[0])
    ref = request['anchors'][index]
    sn = json.loads(Path(ref['snapshot']).read_text(encoding='utf-8-sig'))
    raw = Path(sn['sourcePath']).read_bytes()
    ms = sn['levels'][0]['meshes']
    tables = sn['tables']
    print('Custom lower anchor',ref['reference'],flush=True)
    if len(ms)!=5 or len(tables['Shapes'])!=1:
        raise ValueError('Unsupported anchor layout')
    def values(i,field,size,dtype):
        col=ms[i]['fields'][field]
        return np.ndarray((ms[i]['vertexCount'],size),dtype,raw,col['offset'],(col['stride'],np.dtype(dtype).itemsize))
    def triangles(i):
        return np.frombuffer(raw,'<u2',ms[i]['indexCount'],ms[i]['indexOffset']).reshape(-1,3).astype(int)
    def shape_info(i):
        s=next(r for r in tables['ShapeMeshes'] if r['MeshIndexOffset']==ms[i]['startIndex'])
        rows=tables['ShapeValues'][s['ShapeValueOffset']:s['ShapeValueOffset']+s['ShapeValueCount']]
        return [(r['BaseIndicesIndex'],r['ReplacingVertexIndex']) for r in rows]
    off=np.cumsum([0]+[m['vertexCount'] for m in ms])
    v=np.vstack([values(i,0,3,'<f4') for i in range(len(ms))]).astype(float)*1000
    t=np.vstack([triangles(i)+off[i] for i in range(len(ms))])
    name='fit'
    x,k=np.unique(p[f].reshape(-1,3),axis=0,return_index=True)
    y=target.reshape(-1,3)[k]
    new,J=transfer(x,y,v,40,.003)
    if not np.isfinite(new).all() or not np.isfinite(J).all():
        raise ValueError('Nonfinite custom transfer')
    # Weight by body correspondence, retaining authored weighting away from skin.
    dist,fi,bc=closest_surface(v,p[f])
    aw=a['weights']
    near=np.einsum('ni,nij->nj',bc,aw[idx[fi]])
    def field(n):
        return np.array([np.where(a['bones']==key)[0][0] if key in a['bones'] else len(a['bones']) for key in n])
    def pack(w):
        ii=np.argsort(-w,axis=1,kind='stable')[:,:8]
        wt=np.take_along_axis(w,ii,axis=1)
        wt*=255/np.maximum(wt.sum(1)[:,None],1.e-12)
        b=np.floor(wt).astype(int)
        order=np.argsort(b-wt,axis=1)

        for j in range(8):
            mask=(255-b.sum(1))>0
            b[mask,order[mask,j]]+=1
        ii[b==0]=0
        assert (b.sum(1)==255).all()
        return np.column_stack([b,ii]).astype('u1')
    def pose(m):
        tab=shape_info(m)
        result={}
        if len(tab):
            for b,r in tab:result[int(b)]=int(r)
        return result
    # Walk the actual topological seam. Place existing points along the target
    # polygon and insert missing AF corners at ordered positions on each edge.
    def phase(q):
        return np.arctan2(q[:,0],q[:,2]-20)%(2*np.pi)
    e=boundary(t,weld(v))[0]
    wa=np.unique(e[(v[e,1]>base['positions'][ids,1].min()-.5).all(1)])
    if len(wa)<3:raise ValueError('Anchor lacks a waist boundary')
    wa=wa[np.argsort(phase(v[wa]))]


    # Neutral AF waist establishes ordered target station angles.
    order=np.argsort(phase(base['positions'][ids]))
    ti=ids[order];angles=phase(base['positions'][ti]);dst=a['positions'][ti];tw=aw[ti]
    we=phase(v[wa]);N=len(ti)
    welded=weld(v)
    ring=set(wa.tolist())
    def sample(th):
        j=np.searchsorted(angles,th,side='right')%N;i=(j-1)%N
        u=((th-angles[i])%(2*np.pi))/((angles[j]-angles[i])%(2*np.pi))
        return dst[i]*(1-u)+dst[j]*u,tw[i]*(1-u)+tw[j]*u
    # Snap nearly coincident stations, avoiding sliver triangles.
    for i,h in enumerate(we):
        dh=np.angle(np.exp(1j*(angles-h)));j=np.argmin(abs(dh))
        if abs(dh[j])<.012:we[i]=angles[j]
    matched={}
    for i,wid in enumerate(wa):
        q,w=sample(we[i]);mask=welded==wid
        matched[wid]=we[i];new[mask]=q;near[mask]=w;dist[mask]=0
    # Transport any duplicate alternate-shape points at this interface with it.
    for b,r in pose(0).items():
        src=t.ravel()[b]
        if welded[src] in ring:
            new[r]=new[src];near[r]=near[src];dist[r]=0
    print('waist input',len(wa),'target',N,'jac',np.min(np.linalg.det(J)),flush=True)
    def combine(s1,s2,u):
        out=s1.copy()
        for off,sz in [(0,3),(20,4)]:
            z1=s1[off:off+4*sz].view('<f4');z2=s2[off:off+4*sz].view('<f4')
            value=z1*(1-u)+z2*u
            out[off:off+4*sz]=(unit(value) if off==0 else value).astype('<f4').view('u1')
        tan=unit((s1[12:15].astype(float)*(1-u)+s2[12:15]*u)-127.5)
        out[12:15]=np.rint((tan+1)*127.5).astype('u1')
        return out

    ta=t.copy()
    cursor=0
    for mesh in range(5):
        for b,r in pose(mesh).items():ta.ravel()[cursor+b]=off[mesh]+r
        cursor+=ms[mesh]['indexCount']
    assert np.all(t.shape==ta.shape)
    changed=t!=ta
    use=changed & ~np.isin(welded[t],wa)
    new[ta[use]]=new[t[use]]+v[ta[use]]-v[t[use]]
    new=guard(v,new,t,ta,np.flatnonzero(np.isin(welded,wa)))
    out=[]
    for m,info in enumerate(ms):
        n=info['vertexCount'];sl=slice(off[m],off[m+1]);tr=triangles(m)

        extra_bones=[str(b) for b in a['bones'][aw[np.unique(idx)].max(axis=0)>0] if b not in info['palette']]
        pal=info['palette']+extra_bones
        afw=np.column_stack((near[sl],np.zeros(n)))[:,field(pal)]
        k=4 if m<4 else 8
        wt=values(m,1,k,'u1').astype(float)/255
        bi=values(m,2,k,'u1')
        orig=np.zeros_like(afw);np.add.at(orig,(np.arange(n)[:,None],bi),wt)
        blend=np.clip((18-dist[sl])/13,0,1)[:,None]
        w=blend*afw+(1-blend)*orig
        z1=info['fields'][3]
        stride=z1['stride']
        stream=np.frombuffer(raw,'u1',n*stride,z1['offset']).reshape(n,stride).copy()
        normal=unit(np.linalg.solve(J[sl],stream[:,:12].copy().view('<f4')[:,:,None])[:,:,0])
        stream[:,:12]=normal.astype('<f4').view('u1')
        tan=np.einsum('ni,nij->nj',stream[:,12:15].astype(float)/127.5-1,J[sl])
        tan=unit(tan-(tan*normal).sum(1)[:,None]*normal)
        stream[:,12:15]=np.rint((tan+1)*127.5).astype('u1')
        srcshape=pose(m);shape=[];indices=[];add=[];weights=[];attrs=[]
        for face,row in enumerate(tr):
            corners=[(int(i),srcshape.get(3*face+j)) for j,i in enumerate(row)]
            extra=[]
            if m==0:
                for j in range(3):
                    aa,bb=row[j],row[(j+1)%3];i1,i2=welded[aa],welded[bb]
                    if i1 not in ring or i2 not in ring:continue
                    h1,h2=matched[i1],matched[i2]
                    delta=np.angle(np.exp(1j*(h2-h1)))
                    assert abs(delta)<.65 and abs(delta)>1e-8
                    us=np.angle(np.exp(1j*(angles-h1)))/delta
                    for ix in np.argsort(us):
                        u=us[ix]
                        if not 1e-6<u<1-1e-6:continue
                        extra.append((n+len(add),None));add.append(dst[ix]);weights.append(np.r_[tw[ix],0][field(pal)])
                        attrs.append(combine(stream[aa],stream[bb],u))
                    if extra:
                        corners=corners[j:]+corners[:j];break
            path=[corners[0]]+extra+[corners[1]]
            for aa,bb in zip(path,path[1:]):
                for vertex,alt in [aa,bb,corners[2]]:
                    if alt is not None:shape.append([len(indices),alt])
                    indices.append(vertex)
        if add:
            stream=np.vstack([stream,attrs]);w=np.vstack([w,weights])
        xyz=np.vstack([new[sl],add]) if add else new[sl]
        ss=np.column_stack([(xyz*.001).astype('<f4').view('u1'),pack(w)])
        ss.tofile(root/f'{name}.{m}.s0');stream.tofile(root/f'{name}.{m}.s1')
        assert info['subMeshCount']==1
        rec=dict(i=m,extra=extra_bones,vertices=len(ss),indices=indices,submeshes=[[0,len(indices)]])
        if any(x['MeshIndexOffset']==info['startIndex'] for x in tables['ShapeMeshes']):rec['shape']=shape
        out.append(rec)
        print('draw',m,len(ss),len(add),len(indices)//3,len(shape),flush=True)
    (root/'custom.json').write_text(json.dumps(dict(index=index,draws=out)))
