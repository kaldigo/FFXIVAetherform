"""Garment-aware chest rings on the composed female fitting body."""
import numpy as np
import shape_prototype as sp
from scipy.ndimage import gaussian_filter1d

def cut(p,k,x):
    a=p[:,:,k];b=np.roll(a,-1,axis=1);i,j=np.where((a<=x)&(b>x)|(b<=x)&(a>x))
    fraction=(x-a[i,j])/(b[i,j]-a[i,j])
    v=p[i,j]+fraction[:,None]*(p[i,(j+1)%p.shape[1]]-p[i,j])
    return i,v

def adjust(g,tri):
    def dip(q):
        a,b,c=[cut(q,0,x)[1][:,2].max(initial=-100) for x in (-50,0,50)]
        return (a+c)*.5-b
    def ramp(v):
        x=np.clip(v,0,1)
        return x*x*(3-2*x)
    rows=[]
    for j in np.where(g['branch']=='torso')[0]:
        s=g['source'][j:j+1];r=g['target'][j:j+1]
        y=s[0,:,1].mean()
        _,v=cut(tri,1,y)
        a=dip(s);b=dip(r);c=dip(v.reshape(-1,2,3))
        fill=0 if any(cut(v.reshape(-1,2,3),0,x)[1][:,2].max(initial=-100)<40 for x in (-50,0,50)) else np.clip(b-a,0,16)*(1-np.clip(c/max(a,1),0,1))*ramp(a/7)
        rows.append([y,fill])
    ys,fill=np.array(rows).T
    for name in ('torso','lower-breast','upper-breast'):
        idx=np.where(g['branch']==name)[0]
        q=g['target'][idx];x,y,z=q.transpose(2,0,1)
        delta=gaussian_filter1d(z,1.35,axis=1,mode='wrap')-z
        if name=='torso':
            delta+=gaussian_filter1d(z,1.65,axis=0,mode='nearest')-z
        change=np.clip(delta,0,4)
        extra=np.interp(g['source'][idx,:,1],ys,gaussian_filter1d(fill,.8))*ramp((54-abs(x))/39)
        change=np.maximum(change,extra)
        change*=ramp((z-40)/40)*ramp((y-1030)/45)*ramp((1280-y)/25)

        g['target'][idx,:,2]+=change



def smooth(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)
def anchored_base(shape,span=28):
    stock=sp.vanilla('female')[0]
    m=sp.read(shape/'fitting.npz')
    target=m['positions'][m['triangles']]
    frame=sp.frame(stock)
    src=sp.root(stock/frame)
    dst=sp.root(target/frame)
    # Place one shared stationary anchor below both roots. Bound the
    # derivative of the inverse mapping for large upward moves as well.
    anchor=min(src.min(),dst.min())-max(span,1.7*np.max(abs(dst-src)))
    print('anchors',src,dst,anchor,flush=True)
    original=sp.female_sections
    def anchored(mesh,shift):
        v=mesh.copy()
        x,y,z=v.transpose(2,0,1)
        delta=np.interp(x,[-30,30],shift)
        root=np.interp(x,[-30,30],src)+delta
        front=np.clip((z-5)/55,0,1)*np.clip((150-abs(x))/45,0,1)
        below=smooth((y-anchor)/(root-anchor))
        above=smooth((1295-y)/np.maximum(1295-root,1))
        y-=delta*front*below*above
        g,keys=sp.sections(v)
        return {k:(g['source_face'][j],g['source_barycentric'][j],g['oriented_axis'][j]) for k,j in keys.items()}
    sp.female_sections=anchored
    try: g,_=sp.rings(stock,target,'female')
    finally: sp.female_sections=original
    return g, float(src.mean())

def make(shape,cloth):
    # Only the bridge depends on the garment. The shape directory is
    # already keyed by the resolver, body, transforms and stock geometry.
    import os,tempfile
    path=shape/'anchored-rings.npz'
    if path.exists():
        with np.load(path) as archive:
            g=dict(archive)
        root=float(g.pop('_root'))
    else:
        g,root=anchored_base(shape)
        with tempfile.NamedTemporaryFile(dir=shape,delete=False) as handle:
            temp=type(path)(handle.name)
            np.savez(handle,_root=root,**g)
        try:
            if not path.exists():os.replace(temp,path)
        except PermissionError:
            if not path.exists():raise
        finally:
            temp.unlink(missing_ok=True)
    adjust(g,cloth)
    blend(g,root)
    soften_bridge(g,root)
    return g

def blend(g,root):
    ids=np.isin(g['branch'],['torso','lower-breast','upper-breast'])
    s=g['source'][ids].reshape(-1,3)
    d=(g['target'][ids]-g['source'][ids]).reshape(-1,3)
    x,y,z=s.T

    w=smooth((y-root+95)/50)*smooth((root+8-y)/14)*smooth((z-45)/35)*smooth((125-abs(x))/30)
    idx=np.where(w>0)[0]
    if not len(idx):return
    # Smooth the forward displacement across the front, preserving anchored heights.
    front=np.where((z>45)&(y>root-135)&(y<root+40))[0]
    q=s/[13,16,22]
    from scipy.spatial.distance import cdist
    K=np.exp(-.5*cdist(q[idx],q[front],'sqeuclidean'))
    dz=(K@d[front,2])/K.sum(1)-d[idx,2]
    add=np.zeros(len(s))
    add[idx]=np.clip(dz,-3,4)*w[idx]
    print('delta correction',add.min(),add.max(),flush=True)
    g['target'][ids,:,2]+=add.reshape(g['target'][ids,:,2].shape)

def soften_bridge(g,root):
    # Blend displacement across intersecting breast guides above the root.
    # Keep the lateral coordinates, lower anchor and abdomen unchanged.
    ids=np.where(np.isin(g['branch'],['torso','lower-breast','upper-breast']))[0]
    source=g['source'][ids].reshape(-1,3)
    target=g['target'][ids].reshape(-1,3)
    delta=target-source
    x,y,z=source.T
    weight=smooth((y-max(1198.,root))/18)*smooth((1290-y)/20)*smooth((105-abs(x))/30)*smooth((z-40)/25)
    rows=np.where(weight>0)[0]
    front=np.where((z>35)&(y>1180)&(y<1300)&(abs(x)<130))[0]
    from scipy.spatial.distance import cdist
    K=np.exp(-.5*cdist(source[rows]/[18,14,25],source[front]/[18,14,25],'sqeuclidean'))
    correction=(K@delta[front])/K.sum(1)[:,None]-delta[rows]
    correction[:,0]=0
    correction=np.clip(correction,[0,-2,-4],[0,2,4])*weight[rows,None]
    target[rows]+=correction
    g['target'][ids]=target.reshape(g['target'][ids].shape)
