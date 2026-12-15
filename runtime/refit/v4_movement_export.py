"""Final clearance and support-linked weights for the simplified V4 garment."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from compare_af_bases import closest_surface
from mesh_crossings import crossing_pairs
from v4_ring_contact import strict_crossing
from v4_deformation import normals, surface
from v4_quality import segments
from v4_movement import movement_weights

def norm(z):
 return np.linalg.norm(z,axis=-1)

def cross(X,t,Y,q):
 a=X[t];b=Y[q];i,j=crossing_pairs(a,b).T
 valid=strict_crossing(a[i],b[j]);i=i[valid];j=j[valid]
 if not len(i):return i,j,np.empty((0,2,3)),np.empty(0)
 S,L=segments(a[i],b[j])
 return i,j,S,L

def select_clearance(key,x,t,y,q):
 tree=cKDTree(x)

 d,f,b,h,n,g=surface(x,y[q],normals(y[q]))
 used=np.unique(t)
 ids=used[d[used]<.99999]
 if not len(ids):
  print('no vertices within clearance target, unchanged',flush=True)
  return x.copy(),d,f,b
 print('under',len(ids),'min',g[d<1.0001].min(),flush=True)
 best=None
 old=selfpairs(x,t)
 initial=(d,f,b,h,n,g)
 reference_normals=normals(x[t])
 body=y[q]
 body_normals=normals(body)
 def moved_surface(prev,current,previous):
  changed=np.any(prev!=current,axis=1)
  if not changed.any():return previous
  update=surface(current[changed],body,body_normals)
  result=tuple(v.copy() for v in previous)
  for full,part in zip(result,update):full[changed]=part
  return result
 radii=(6,10,16,24)
 for width in radii:
  d,f,b,h,n,g=initial
  radius=width
  # Shared displacement field, taking strongest clearance requirement in adjacent layers.
  links=tree.sparse_distance_matrix(cKDTree(x[ids]),radius,output_type='coo_matrix')
  r,c=links.row,links.col
  amt=(1-g[ids[c]])*(1-links.data/radius)
  peak=np.zeros(len(x));np.maximum.at(peak,r,amt)
  u=np.zeros_like(x);np.add.at(u,r,n[ids[c]]*amt[:,None]**5)
  u/=np.maximum(norm(u)[:,None],1e-12)
  new=x+u*peak[:,None]
  hits=selfpairs(new,t)
  flips=(normals(new[t])*reference_normals).sum(1)<=0
  print(radius,len(hits-old),sum(flips),flush=True)
  # Preserve the old widest-radius rollback when no field passed.
  if (hits-old or flips.any()) and (width!=radii[-1] or best is not None):
   continue
  for it in range(12):
   if not hits-old and not flips.any():break
   reject=np.union1d(np.flatnonzero(flips),np.array(list(hits-old),dtype=int))
   frac=np.clip(cKDTree(x[np.unique(t[reject])]).query(x)[0]/8.,0,1)
   new=x+(new-x)*frac[:,None];hits=selfpairs(new,t);flips=(normals(new[t])*reference_normals).sum(1)<=0
  if hits-old or flips.any():continue
  d,f,b,h,n,g=moved_surface(x,new,initial)
  for it in range(6):
   sel=np.intersect1d(np.unique(t),np.flatnonzero(d<.999))
   if not len(sel):break
   trial=new.copy()
   for radius in (5,9,14,22,32):
    links=cKDTree(new).sparse_distance_matrix(cKDTree(new[sel]),radius,output_type='coo_matrix')
    r,c=links.row,links.col
    amt=(1.-g[sel[c]])*(1-links.data/radius)
    peak=np.zeros(len(x));np.maximum.at(peak,r,amt)
    u=np.zeros_like(x);np.add.at(u,r,n[sel[c]]*amt[:,None]**4)
    candidate=new+u/np.maximum(norm(u)[:,None],1e-12)*peak[:,None]
    if norm(candidate-x).max()>4:continue
    if ((normals(candidate[t])*reference_normals).sum(1)<=0).any():continue
    if selfpairs(candidate,t)-old:continue
    trial=candidate;break
   if np.array_equal(trial,new):break
   d,f,b,h,n,g=moved_surface(new,trial,(d,f,b,h,n,g))
   new=trial
   print('step',it,radius,len(sel),sum(d[np.unique(t)]<.999),flush=True)
  # Vertices can all be clear while a triangle still cuts the body.
  length=float(cross(new,t,y,q)[3].sum())
  inside=float(np.maximum(-g[used],0).sum())
  shortfall=float(np.maximum(1-d[used],0).sum())
  score=(inside,length,shortfall,width)
  print('candidate',width,'inside_mm',inside,'intersection_mm',length,'deficit_mm',shortfall,flush=True)
  if best is None or score<best[0]:
   best=(score,new,d,f,b)
  if inside==0 and length==0 and d[used].min()>=.99:
   break
 if best is None:return x.copy(),initial[0],initial[1],initial[2]
 score,new,d,f,b=best
 print('selected',score[-1],flush=True)
 print('final',key,'under .99',sum(d[np.unique(t)]<.99),'min',d[np.unique(t)].min(),'rest',score[1],'max push',norm(new-x).max(),flush=True)
 return new,d,f,b

def selfpairs(X,t):
 A=X[t];i,j=crossing_pairs(A,A,self_faces=t).T
 mask=strict_crossing(A[i],A[j]);return set(zip(i[mask],j[mask]))

def apply_movement(job,src,analysis,geometry):
 raw=Path(job['source']).read_bytes()
 a,g=analysis,geometry
 F=g['position'][g['triangles']];N=normals(F)
 sheets=np.array([a['zones'][i]['sheet'] for i in g['zone']])
 native_skin={int(mid) for mid in np.unique(g['sourceMesh']) if all(a['zones'][j]['model']=='skin' for j in np.unique(g['zone'][g['sourceMesh']==mid]))}
 draws=[m for m in job['meshes'] if not m['skin'] and m['mesh'] not in native_skin]
 if not any(m["faces"] for m in draws):return dict(convertedGroups=0)
 cloth=np.flatnonzero(np.isin(g['sourceMesh'],[m['mesh'] for m in draws]))
 corners=[];labs=[];data=json.loads(Path(job['nativeBodies']).read_text(encoding='utf-8-sig'));verts=[];tris=[]
 for k in ['_dwn','_top']:
  b=data[k];lookup={r['vertex']:i for i,r in enumerate(b['vertices'])};tris.append(np.array([lookup[j] for j in b['indices']]).reshape(-1,3)+len(verts));verts+=b['vertices']
 q=np.vstack(tris);y=np.array([r['position'] for r in verts])*1000
 ns=sorted({n for r in verts for n in r['weights']}|{n for m in src['levels'][0]['meshes'] for n in m['palette']})
 V=np.array([[r['weights'].get(n,0)/255 for n in ns] for r in verts])
 native=[]
 for draw in draws:
  mid=draw['mesh'];m=src['levels'][0]['meshes'][mid]
  fields={j['usage']:j for j in m['fields'][::-1]}
  def field(j):
   u=fields[j];return np.ndarray((m['vertexCount'],4),'u1',raw,u['offset'],(u['stride'],1)).astype(int)
  v=field(1);bones=field(2);bones[v==0]=0
  w=np.zeros((len(v),len(ns)));np.add.at(w,(np.arange(len(v))[:,None],np.array([ns.index(n) for n in m['palette']])[bones]),v)
  w/=w.sum(1,keepdims=True).clip(1)
  tri=np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3)
  fi=np.flatnonzero(g['sourceMesh']==mid);fi=fi[np.argsort(g['sourceFirstIndex'][fi])]
  if not np.array_equal(g['sourceFirstIndex'][fi],np.arange(len(tri))*3):raise ValueError('Invalid native movement face mapping')
  c=[u for f in draw['faces'] for u in f['corners']]
  nf=np.array([u['nativeFace'] for u in c]);bc=np.array([u['bary'] for u in c])
  labs.extend(sheets[fi[nf[::3]]]);corners.extend(c)
  native.append(np.einsum('ij,ijk->ik',bc,w[tri[nf]]))
 labels=np.array(labs);groups,first,inv=np.unique([r['group'] for r in corners],return_index=True,return_inverse=True)
 t=inv.reshape(-1,3);orig=np.array([r['positionMm'] for r in corners])[first]
 native=np.vstack(native)[first];del corners
 x,d,f,b=select_clearance('V4',orig,t,y,q)
 fixed={r['group'] for m in job['meshes'] for face in m['faces'] for r in face['corners'] if m['skin'] or m['mesh'] in native_skin or r.get('waistPin')}
 keep=np.isin(groups,list(fixed))
 if np.any(x[keep]!=orig[keep]):
  x[keep]=orig[keep];d[keep],f[keep],b[keep]=closest_surface(x[keep],y[q])
 W=movement_weights(native,np.einsum('ij,ijk->ik',b,V[q[f]]),d,t,labels,a['zones'])

 group_ids=groups;index={k:i for i,k in enumerate(groups)}
 # Collapse coincident render copies before ranking supports.
 groups={}
 for k in np.unique(sheets[cloth]):
  ids=np.flatnonzero(sheets==k)
  signature=tuple(sorted(tuple(sorted(map(tuple,h.round(3)))) for h in F[ids]))
  groups.setdefault(signature,[]).append(int(k))
 parts={}
 for group in groups.values():
  k=min(group)
  ids=np.flatnonzero(sheets==k)
  zones=[v for v in a['zones'] if v['sheet']==k]
  role=max(zones,key=lambda v:v['areaMm2'])
  pts=np.array([h for v in zones for h in v.get('support',{}).get('points',[])])
  parts[k]=dict(group=group,role=role.get('effectiveModel',role['model']),area=g['area'][ids].sum(),pts=pts,ids=ids)
 links={}
 # Only the nearest eligible host contributes to a sheet's weights. Exclude
 # distant bounds before projecting roots and stop at the first valid host.
 hosts=list(parts)
 low=np.array([F[parts[k]['ids']].min((0,1)) for k in hosts])
 high=np.array([F[parts[k]['ids']].max((0,1)) for k in hosts])
 samples=np.array([[i,j,7-i-j] for i in range(1,6) for j in range(1,7-i)])/7
 for k,part in parts.items():
  if part['role']!='supported-sheet' or not len(part['pts']):continue
  ids,pts=part['ids'],part['pts']
  gap=np.maximum(np.maximum(low-pts.max(0),pts.min(0)-high),0.)
  candidates=[]
  for host_index in np.flatnonzero(norm(gap)<=24.+1.e-8):
   j=hosts[host_index]
   host=parts[j]
   if j==k:continue
   if host['role']=='supported-sheet':
    if host['area']<=part['area']:continue
   elif host['role'] not in ('body-relative','articulated-shell'):continue
   dist=float(closest_surface(pts,F[host['ids']])[0].min())
   if dist<=24:candidates.append((dist,j))
  if not candidates:continue
  probes=(samples@F[ids]).reshape(-1,3)
  directions=N[ids].repeat(len(samples),0)
  mass=np.repeat(g['area'][ids],len(samples))
  for _,j in sorted(candidates,key=lambda entry:entry[0]):
   dest=parts[j]['ids']
   d,f,_=closest_surface(probes,F[dest])
   align=np.abs((directions*N[dest[f]]).sum(1))
   if np.any((d<=12)&(align>.5)&(mass>0)):
    links[k]=j
    break
 def pack(w):
  ids=np.argsort(-w,axis=1,kind='stable')[:,:8]
  a=np.take_along_axis(w,ids,1);a*=255/a.sum(1,keepdims=True)
  r=np.floor(a);r+=np.argsort(np.argsort(-(a-r),axis=1),axis=1)<(255-r.sum(1))[:,None]
  result=np.zeros_like(w);np.put_along_axis(result,ids,r/255,1)
  return result
 w=W.copy();mapping={}
 for k,host in links.items():
  src=parts[k]['group'];dst=parts[host]['group']
  mapping[str(src)]=dst
  tr=t[np.isin(labels,src)]
  ids=np.unique(tr);target=t[np.isin(labels,dst)]
  if not len(ids) or not len(target):continue
  d,f,b=closest_surface(x[ids],x[target])
  ref=np.einsum('ij,ijk->ik',b,W[target[f]])
  e=np.unique(np.sort(np.vstack([tr[:,[i,(i+1)%3]] for i in range(3)]),1),axis=0)
  G=csr_matrix((np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1),tuple(np.searchsorted(ids,e).T)),shape=(len(ids),)*2)

  u=np.clip((95-d)/83,0,1)
  delta=(ref-W[ids])*(u*u*(3-2*u))[:,None]
  moved=W[ids].copy()
  for block in np.array_split(np.arange(len(ids)),max(1,int(np.ceil(len(ids)**2/2000000)))):
   H=np.exp(-.5*(dijkstra(G,directed=False,indices=block)/35)**2)
   moved[block]=np.maximum(0,moved[block]+(H/H.sum(1,keepdims=True))@delta)
  w[ids]=moved/moved.sum(1,keepdims=True)
 w=pack(w)
 for draw in draws:
  for face in draw['faces']:
   for u in face['corners']:u['positionMm']=x[index[u['group']]].tolist()
 job['movement']={int(k):{ns[j]:round(255*row[j]) for j in np.flatnonzero(row)} for k,row in zip(group_ids,w) if k not in fixed}
 return dict(convertedGroups=len(job['movement']),supportLinks=mapping,maximumPushMm=float(norm(x-orig).max()))
