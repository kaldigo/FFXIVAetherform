"""Leg visibility in neutral AF coordinates, shared by bare and UV-cut skin."""
from pathlib import Path
import numpy as np

# Positive-X stock e0000 skin loops at the top of atr_hiz and atr_sne,
# in mm. Both sides use the same mirrored contour. The lower end of
# atr_sne is the existing open ankle loop shared with the feet.
LOOPS = {'female': [[[44.24194, 703.17608, 70.49188],
             [85.32178, 702.78579, 92.12972],
             [20.32203, 703.2761, 21.42157],
             [86.55643, 702.76064, -59.67886],
             [39.88599, 703.41659, -40.535],
             [20.32203, 703.2761, 21.42157],
             [151.33868, 702.82769, 20.23429],
             [132.44243, 702.08806, -33.08122],
             [132.69334, 702.90995, 71.62999]],
            [[88.69874, 408.46375, 45.90194],
             [122.29005, 413.65457, 29.87155],
             [126.02806, 426.64048, -51.7307],
             [57.77353, 410.41082, 29.41068],
             [140.63877, 421.7712, -10.90111],
             [50.3328, 421.31093, -47.52696],
             [38.56541, 414.88811, -6.72561],
             [88.23883, 426.53778, -67.20585],
             [38.56541, 414.88811, -6.72561]]],
 'standard': [[[18.55467, 734.8429, 24.46597],
               [89.33309, 734.8429, 109.34467],
               [144.10064, 734.8429, 87.05416],
               [168.45369, 734.8429, 26.17608],
               [148.16979, 734.8429, -33.74768],
               [96.3357, 734.8429, -65.52656],
               [43.26308, 734.8429, 90.34617],
               [37.86254, 734.8429, -43.38976],
               [18.55467, 734.8429, 24.46597]],
              [[135.78926, 432.87396, 38.4406],
               [158.02442, 441.62089, -7.39158],
               [143.02553, 448.79934, -58.81175],
               [49.89535, 443.77843, -58.35309],
               [93.36033, 449.35122, -78.08337],
               [94.65327, 426.92861, 58.29106],
               [58.74329, 430.10926, 37.44679],
               [35.22341, 435.56681, -6.88638],
               [35.22341, 435.56681, -6.88638]]]}

def distances(points, layout):
    x,y,z=points.T
    values=[]
    for ring in LOOPS['standard' if layout=='highlander' else layout]:
        a,b,c=np.unique(ring,axis=0).T
        cx,cz=(a.min()+a.max())/2,(c.min()+c.max())/2
        height=np.interp(np.arctan2(z-cz,abs(x)-cx),np.arctan2(c-cz,a-cx),b,period=2*np.pi)
        values.append(y-height)
    return np.stack(values,axis=-1)

def split(vertices, distance, enabled, interpolate):
    # Each vertex carries signed distances on the original AF face.
    # Interpolate those fields through UV cuts to keep coincident edges.
    poly=list(zip(vertices,distance))
    for band in (0,1):
        if not enabled[band]:continue
        upper,lower=[],[]
        for j,(v,d) in enumerate(poly):
            u,e=poly[j-1]
            a,b=e[band],d[band]
            if a*b<0:
                f=a/(a-b)
                node=(interpolate(u,v,f,band),e+f*(d-e))
                upper.append(node)
                lower.append(node)
            if b>=0:upper.append((v,d))
            if b<=0:lower.append((v,d))
        for i in range(2,len(upper)):
            yield band,[upper[j][0] for j in (0,i-1,i)]
        poly=lower
        if len(poly)<3:return
    for i in range(2,len(poly)):
        yield 2,[poly[j][0] for j in (0,i-1,i)]

def arm_distances(points, layout):
    """Signed distances in mm to the two e0000 sleeve cuts in rest space."""
    x,y,z=points.T
    x=np.abs(x)
    # Fit each plane through the stock shared submesh loop on the positive
    # arm, then mirror it. The waist lies beyond the infinite planes too.
    if layout=='female':
        upper=1.00930531*y-.045181*z-984.6572
        lower=1.01220783*y+.012878*z-728.5026
    else:
        upper=1.00262577*y-.001152*z-1010.8283
        lower=1.00456109*y+.000233*z-723.6069
    return np.stack((np.maximum(upper,170.)-x,lower-x),axis=1)


def leg_streams(folder,layout):
    return _streams(folder,layout,False)[:2]


def arm_streams(folder,layout):
    return _streams(folder,layout,True)[:2]


def _streams(folder,layout,arms):
    stream=np.fromfile(folder/'positions.bin','u1').reshape(-1,28)
    attr=np.fromfile(folder/'attributes.bin','u1').reshape(-1,24)
    t=np.fromfile(folder/'indices.bin','<u2').reshape(-1,3)
    p=stream[:,:12].view('<f4').astype(float)
    d=(arm_distances if arms else distances)(p*1000,layout)
    d[abs(d)<.0001]=0
    edges={}
    extra=[]
    attrs=[]
    parts=[[],[],[]]
    def edge(i,j,f,band):
        key=(min(i,j),max(i,j),band)
        if key in edges:return edges[key]
        idx=len(stream)+len(extra)
        edges[key]=idx
        w=np.bincount(stream[[i,j],20:].ravel(),weights=(stream[[i,j],12:20]*np.array([[1-f],[f]])).ravel(),minlength=8)
        ids=np.argsort(-w,kind='stable')[:8]
        mass=w[ids]*(255/w[ids].sum())
        q=np.floor(mass).astype(int)
        q[np.argsort(q-mass)[:255-q.sum()]]+=1
        row=stream[i].copy()
        row[:12]=(p[i]+f*(p[j]-p[i])).astype('<f4').view('u1')
        row[12:20]=q
        row[20:]=np.where(q,ids,0)
        extra.append(row)
        a=attr[i if f<.5 else j].copy()
        for offset in (0,16):
            v=np.array([1-f,f])@attr[[i,j],offset:offset+8].view('<f2')
            if not offset:v[:3]/=np.linalg.norm(v[:3])
            a[offset:offset+8]=v.astype('<f2').view('u1')
        axis=np.array([1-f,f])@attr[[i,j],8:11]-127.5
        a[8:11]=np.rint(127.5+127.5*axis/max(np.linalg.norm(axis),1e-8)).clip(0,255)
        attrs.append(a)
        return idx
    for tri in t:
        for part,row in split(tri,d[tri],(True,True),edge):parts[part].extend(row)
    if not all(parts) or len(stream)+len(extra)>65535:raise ValueError('Invalid skin visibility split')
    return (np.concatenate([stream,np.asarray(extra,dtype='u1').reshape(-1,28)]),parts,
            np.concatenate([attr,np.asarray(attrs,dtype='u1').reshape(-1,24)]))


def bare(folder,layout,*,arms=False):
    stream,parts,attr=_streams(folder,layout,arms)
    stream.tofile(folder/'visible-positions.bin')
    attr.tofile(folder/'visible-attributes.bin')
    np.concatenate(parts).astype('<u2').tofile(folder/'visible-indices.bin')
    np.array(list(map(len,parts)),'<i4').tofile(folder/'visible-counts.bin')

def replacement(draw,s,folder,order,layout):
    tables=s['tables']
    names=tables['Attributes']
    masks={face['submesh']:tables['SubMeshes'][face['submesh']]['AttributeMask'] for face in draw['faces']}
    bits=[1<<names.index(n) if n in names else 0 for n in ('atr_hiz','atr_sne')]
    enabled=[any(m&b for m in masks.values()) for b in bits]
    if not any(enabled):return
    # Only split between regions actually present in this skin draw.
    regions=[bits[0] if m&bits[0] else bits[1] if m&bits[1] else 0 for m in masks.values()]
    if len(set(regions))<2:return
    with np.load(Path(folder)/'body.npz') as body:
        field=distances(body['positions'],layout)[body['triangles'][order]]
    out=[]
    def edge(u,v,f,band):
        c=dict(u if f<.5 else v)
        for name in ('positionMm','uv','afBary','normal'):
            c[name]=((1-f)*np.asarray(u[name])+f*np.asarray(v[name])).tolist()
        c['normal']=(c['normal']/np.linalg.norm(c['normal'])).tolist()
        c['group']=tuple(np.round(c['positionMm'],5))
        return c
    for face in draw['faces']:
        corners=face['corners']
        dist=np.array([c['afBary'] for c in corners])@field[corners[0]['afFace']]
        dist[abs(dist)<.0001]=0
        old=masks[face['submesh']]
        for band,tri in split(corners,dist,(0 in regions,enabled[1]),edge):
            bit=(0,bits[0],bits[1])[band]
            if bit not in regions:bit=bits[0] if enabled[0] else 0
            desired=(old&~(bits[0]|bits[1]))|bit
            part=face['submesh']
            if old!=desired:
                match=[i for i,m in masks.items() if m==desired]
                if match:part=match[0]
            out.append(dict(face,id=len(out),corners=[dict(c) for c in tri],submesh=part))
    draw['faces']=out
