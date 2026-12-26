"""Common sleeve and wrist edges for AF skin and fitted glove openings."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree

from leg_boundaries import arm_distances, arm_streams, split, leg_streams


def cycles(points, triangles):
    """Weld UV duplicates for discovery only. Ignore branched/open borders."""
    _, owner, index = np.unique(points.round(3),axis=0,return_index=True,return_inverse=True)
    t = owner[index.ravel()[triangles]]
    edges, counts = np.unique(np.sort(t[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),
                              axis=0,return_counts=True)
    adj = {}
    for i,j in edges[counts==1]:
        adj.setdefault(i,[]).append(j)
        adj.setdefault(j,[]).append(i)
    seen = set()
    for i in sorted(adj):
        if i in seen:continue
        chain = []
        u = i
        while u not in seen and len(adj[u])==2:
            seen.add(u)
            a,b = adj[u]
            prev = chain[-1] if chain else None
            chain.append(u)
            u = b if a==prev else a
        if u==i and len(chain)>=6:
            yield np.array(chain)


def targets(request, layout, legs=False):
    """Use the same topology and byte quantization as the bare torso."""
    slot='_dwn' if legs else '_top'
    folder=Path(request['body'])/slot
    stream,parts=(leg_streams if legs else arm_streams)(folder,layout)
    rest=stream[:,:12].view('<f4').astype(float)*1000
    names=json.loads((folder/'layout.json').read_text())['Bones']
    native=json.loads(Path(request['nativeBodies']).read_text())[slot]['vertices']
    matrices=request.get('matrices')
    def vertex(i):
        if i<len(native):
            return np.asarray(native[i]['position'],np.float32).astype(float)*1000,native[i]['weights']
        weights={names[j]:int(w) for j,w in zip(stream[i,20:],stream[i,12:20]) if w}
        if not matrices:return rest[i],weights
        mat=np.zeros((4,3),np.float32)
        for name,w in weights.items():
            mat+=np.asarray(matrices[name],np.float32).reshape(4,3)*np.float32(w/255)
        p=(np.r_[rest[i]/1000,1].astype(np.float32)@mat)*1000
        return p,weights
    # Each distal region includes the more proximal openings. Select only
    # the interface at the outer edge of that region.
    for band in range(3):
        t=np.concatenate(parts[:band+1]).reshape(-1,3)
        for ids in cycles(rest,t):
            p=rest[ids]
            if not is_limb(p,legs):continue
            # Cut edges lie on the interpolated field, not necessarily on
            # the analytic curve. Identify them by the adjoining region.
            if band<2:
                other=np.unique(parts[band+1])
                if cKDTree(rest[other]).query(p)[0].max()>.002:continue
            elif legs and p[:,1].mean()>300:continue
            coords,weights=zip(*(vertex(i) for i in ids))
            yield band,p,np.asarray(coords),weights


def canonical_positions(draw,request,layout,legs=False):
    """Eliminate unit-conversion rounding at shared edges only."""
    rings=list(targets(request,layout,legs))
    coords=[x for _,_,x,_ in rings]
    weights=[w for _,_,_,rows in rings for w in rows]
    if not coords:return
    coords=np.vstack(coords)
    corners=[c for f in draw['faces'] for c in f['corners']]
    if not corners:return
    # Interpolating transformed corners and transforming a quantized cut
    # vertex do not commute. Require a mutual nearest match so nearby
    # distinct cuts never collapse into the same ring point.
    points=np.asarray([c['positionMm'] for c in corners])
    d,j=cKDTree(coords).query(points,distance_upper_bound=.25)
    _,nearest=cKDTree(points).query(coords)
    for i in np.flatnonzero(np.isfinite(d)):
        if np.linalg.norm(points[i]-points[nearest[j[i]]])>.0001:continue
        corners[i]['positionMm']=coords[j[i]].tolist()
        corners[i]['armWeights']=weights[j[i]]


def split_arms(draw, snapshot, folder, order, layout):
    """Cut skin in rest space, respecting separate and cumulative sleeve masks."""
    tables=snapshot['tables']
    names=tables['Attributes']
    if not any(n in names for n in ('atr_ude','atr_hij')):return
    bits=[1<<names.index(n) if n in names else 0 for n in ('atr_ude','atr_hij')]
    masks={f['submesh']:tables['SubMeshes'][f['submesh']]['AttributeMask'] for f in draw['faces']}
    def region(mask):
        return 2 if mask&bits[1] else 1 if mask&bits[0] else 0
    if len(set(map(region,masks.values())))<2:return
    with np.load(Path(folder)/'body.npz') as b:
        field=arm_distances(b['positions'],layout)[b['triangles'][order]]
    out=[]
    def edge(a,b,f,band):
        c=dict(a if f<.5 else b)
        for key in ('positionMm','uv','afBary','normal'):
            c[key]=((1-f)*np.array(a[key])+f*np.array(b[key])).tolist()
        c['normal']=(c['normal']/np.linalg.norm(c['normal'])).tolist()
        c['group']=tuple(np.round(c['positionMm'],5))
        return c
    for face in draw['faces']:
        part=face['submesh']
        siblings={region(m):i for i,m in masks.items() if (m^masks[part])&~(bits[0]|bits[1])==0}
        siblings[region(masks[part])]=part
        if len(siblings)<2:
            out.append(face)
            continue
        corners=face['corners']
        d=np.array([c['afBary'] for c in corners])@field[corners[0]['afFace']]
        d[abs(d)<.0001]=0
        for level,tri in split(corners,d,(0 in siblings,2 in siblings),edge):
            selected=siblings.get(level,part)
            out.append(dict(face,submesh=selected,corners=[dict(c) for c in tri]))
    for i,f in enumerate(out):f['id']=i
    draw['faces']=out

def is_limb(p,legs):
    return (abs(p[:,0].mean())>15 and p[:,1].mean()<850) if legs else abs(p[:,0].mean())>170


def stock_loops(request,legs=False):
    from reference_surface import field,load_snapshot
    info,raw,meshes=load_snapshot(Path(request['stock']['_dwn' if legs else '_top']))
    names=info['tables']['Attributes']
    attrs=('atr_hiz','atr_sne') if legs else ('atr_ude','atr_hij')
    if not all(n in names for n in attrs):return
    bits=[1<<names.index(n) for n in attrs]
    for m in meshes:
        if 'b0001' not in m['material']:continue
        x=field(raw,m,0)[:,:3]*1000
        tri=np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3)
        region=np.zeros(len(tri),int)
        for b in info['tables']['SubMeshes'][m['subMeshStart']:m['subMeshStart']+m['subMeshCount']]:
            i=(b['IndexOffset']-m['startIndex'])//3
            mask=b['AttributeMask']
            region[i:i+b['IndexCount']//3]=2 if mask&bits[1] else 1 if mask&bits[0] else 0
        for band in range(3):
            for ids in cycles(x,tri[region<=band]):
                if is_limb(x[ids],legs):yield band,x[ids]


def on_loop(points,loop):
    d=np.roll(loop,-1,0)-loop
    a=points[:,None]-loop
    fraction=(a*d).sum(2)/np.maximum(1.e-10,(d*d).sum(1))
    return np.linalg.norm(a-fraction.clip(0,1)[:,:,None]*d,axis=2).min(1).max()


def align(source,target):
    """Find a cyclic correspondence with monotone edge collapses or splits."""
    m,n=len(source),len(target)
    reverse=m<n
    a,b=(target,source) if reverse else (source,target)
    cost=np.linalg.norm(a[:,None]-b,axis=2)**2
    best=np.inf
    for direction in (1,-1):
        for phase in range(len(b)):
            order=(phase+direction*np.arange(len(b)))%len(b)
            d=np.full((len(a),len(b)),np.inf)
            d[0,0]=cost[0,phase]
            for i in range(1,len(a)):
                d[i]=cost[i,order]+np.minimum(d[i-1],np.r_[np.inf,d[i-1,:-1]])
            if d[-1,-1]>=best:continue
            best=d[-1,-1]
            j=len(b)-1
            path=[]
            for i in range(len(a)-1,-1,-1):
                path.append((int(order[j]),i) if reverse else (i,int(order[j])))
                if j and d[i-1,j-1]<=d[i-1,j]:j-=1
    return path[::-1]


def fit_loop(draw,ids,points,target,weights,next_id,shared):
    """Carry the wrist displacement through a short collar. Keep UV splits."""
    from collections import defaultdict
    faces=draw['faces']
    by_source=defaultdict(list)
    for a,b in align(points,target):by_source[ids[a]].append(b)
    mapping={g:values[len(values)//2] for g,values in by_source.items()}
    extra={}
    n=len(target)
    for i,a in enumerate(ids):
        b=ids[(i+1)%len(ids)]
        start,end=mapping[a],mapping[b]
        step=1 if (end-start)%n <= (start-end)%n else -1
        interior=[(start+step*j)%n for j in range(1,((end-start)*step)%n)]
        if interior:extra[a,b]=interior
    # Group every UV copy of a physical point, preserving its authored attributes.
    new_ids={i:next_id+i for i in range(n)}
    origin={c['group']:np.array(c['sourcePositionMm']) for f in faces for c in f['corners']}
    current={c['group']:np.array(c['positionMm']) for f in faces for c in f['corners']}
    delta=np.array([target[mapping[g]]-current[g] for g in ids])
    tree=cKDTree(points)
    moved={}
    for g,p in origin.items():
        if g in mapping or g in shared:continue
        dist,j=tree.query(p,k=3)
        if dist[0]>=18:continue
        w=1/(1+dist**2)
        a=1-dist[0]/18
        moved[g]=(current[g]+(w@delta[j]/w.sum())*a*a*(3-2*a)).tolist()
    def pin(c,k):
        return dict(c,group=new_ids[k],positionMm=target[k].tolist())
    def update(c):
        g=c['group']
        if g in mapping:return pin(c,mapping[g])
        return dict(c,positionMm=moved.get(g,c['positionMm']))
    out=[]
    for face in faces:
        corners=face['corners']
        row=list(map(update,corners))
        if len({c['group'] for c in row})<3:continue
        for i in range(3):
            a,b=corners[i-1],corners[i]
            key=(a['group'],b['group'])
            added=extra.get(key,extra.get(key[::-1],[])[::-1])
            if not added:continue
            chain=[row[i-1]]
            for j,k in enumerate(added):
                f=(j+1)/(len(added)+1)
                c=pin(a,k)
                for name in ('uv','normal','bary','sourcePositionMm','sourceBodyAnchorMm'):
                    c[name]=((1-f)*np.asarray(a[name])+f*np.asarray(b[name])).tolist()
                chain.append(c)
            chain.append(row[i])
            for u,v in zip(chain,chain[1:]):
                out.append(dict(face,corners=[dict(u),dict(v),dict(row[(i+1)%3])]))
            break
        else:out.append(dict(face,corners=row))
    for i,f in enumerate(out):f['id']=i
    draw['faces']=out
    for g in shared.keys() & mapping.keys():
        for c in shared[g]:
            c.update(pin(c,mapping[g]))
    return {new_ids[i]:w for i,w in enumerate(weights)}


def gloves(data,skin_ids,request,layout,legs=False):
    if not skin_ids:return []
    stock=list(stock_loops(request,legs))
    if not stock:return []
    rings=list(targets(request,layout,legs))
    rows=data['meshes']
    fresh=1+max(c['group'] for row in rows for f in row['faces'] for c in f['corners'])
    stats=[]
    for row in rows:
        if row['mesh'] not in skin_ids:continue
        # Attachments that share physical groups must not drift during blending.
        shared={}
        for other in rows:
            if other is row:continue
            for f in other['faces']:
                for c in f['corners']:
                    shared.setdefault(c['group'],[]).append(c)
        corners={c['group']:c for f in row['faces'] for c in f['corners']}
        keys=list(corners)
        remap={k:i for i,k in enumerate(keys)}
        points=np.array([c['sourcePositionMm'] for c in corners.values()])
        tri=np.array([[remap[c['group']] for c in f['corners']] for f in row['faces']])
        for loop in cycles(points,tri):
            p=points[loop]
            for band,ref in stock:
                if on_loop(p,ref)>.05 or on_loop(ref,p)>.05:continue
                side=np.sign(p[:,0].mean())
                candidates=[(x,w) for b,rest,x,w in rings if b==band and np.sign(rest[:,0].mean())==side]
                if len(candidates)!=1:continue
                x,w=candidates[0]
                ids=[keys[i] for i in loop]
                pins=fit_loop(row,ids,p,x,w,fresh,shared)
                data['movement'].update(pins)
                fresh+=len(pins)
                stats.append(dict(band=band,side=int(side),original=len(ids),pinned=len(pins)))
                break
    if stats:
        live={c['group'] for row in rows for f in row['faces'] for c in f['corners']}
        data['movement']={k:v for k,v in data['movement'].items() if int(k) in live}
    return stats

