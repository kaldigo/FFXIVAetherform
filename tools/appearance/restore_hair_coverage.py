"""Close the audited hair-115 ear-root openings using existing scalp vertices only."""
import argparse,hashlib,json,struct,sys,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from build_assets import recipe

TARGET='chara/human/c0801/obj/hair/h0115/model/c0801h0115_hir.mdl'
def sha(data):return hashlib.sha256(data).hexdigest()

def boundary_loops(row,data):
 caps=[];problems=[]
 bit=1<<row['attributes'].index('atr_top')
 for mesh in row['meshes']:
  ears=[p for p in mesh['parts'] if p['hidden'] and p['count'] and p['mask']&bit]
  if not ears:continue
  f=next(f for f in mesh['fields'] if f['usage']==0);v=np.array([struct.unpack_from('<3f' if f['type']==2 else '<4e',data,f['offset']+i*f['stride'])[:3] for i in range(mesh['vertices'])]);weld={};keys=[]
  for q in v:keys.append(weld.setdefault(tuple(np.round(q,5)),len(weld)))
  w=np.array(keys);ev=set();edges=Counter();directed={}
  for p in mesh['parts']:
   tris=np.frombuffer(data,dtype='<u2',count=p['count'],offset=mesh['indexBuffer']+p['offset']*2).reshape(-1,3)
   if p in ears:ev.update(w[tris].flat);continue
   if p['hidden']:continue
   for tri in tris:
    t=w[tri]
    if len(set(t))<3:continue
    for i in range(3):
     a,b=int(t[i]),int(t[(i+1)%3]);k=tuple(sorted((a,b)));edges[k]+=1;directed[k]=(a,b,int(tri[i]),int(tri[(i+1)%3]),p['mask'])
  g=defaultdict(set)
  for (a,b),count in edges.items():
   if count==1:g[a].add(b);g[b].add(a)
  seen=set()
  for a in g:
   if a in seen:continue
   group=[];stack=[a];seen.add(a)
   while stack:
    x=stack.pop();group.append(x)
    for y in g[x]-seen:seen.add(y);stack.append(y)
   shared=len(set(group)&ev)
   if shared<3 or shared/len(group)<.6:continue
   if any(len(g[x])!=2 for x in group) or not 3<=len(group)<=40:
    problems.append({'lod':mesh['lod'],'vertices':len(group),'shared':shared,'degrees':dict(Counter(len(g[x]) for x in group))});continue
   loop=[a];previous=None
   while True:
    nxt=next(x for x in g[loop[-1]] if x!=previous);previous=loop[-1]
    if nxt==a:break
    loop.append(nxt)
   # Reverse the existing boundary winding to close it outward.
   if directed[tuple(sorted(loop[:2]))][:2]==tuple(loop[:2]):loop=list(reversed(loop))
   if any(directed[tuple(sorted((loop[i],loop[(i+1)%len(loop)])))][:2]!=(loop[(i+1)%len(loop)],loop[i]) for i in range(len(loop))):
    problems.append({"lod":mesh["lod"],"vertices":len(loop),"shared":shared,"reason":"inconsistent winding"});continue
   ids=[];masks=[];pairs=[]
   for i,x in enumerate(loop):
    y=loop[(i+1)%len(loop)];a,b,ia,ib,mask=directed[tuple(sorted((x,y)))];assert (a,b)==(y,x),(row['game'],'inconsistent winding');ids.append(ib);masks.append(mask);pairs.append([ib,ia])
   caps.append({'lod':mesh['lod'],'mesh':mesh['id'],'indices':ids,'masks':masks,'positions':v[ids].tolist(),'shared':shared,'edge_vertices':pairs})
 return caps,problems

def triangulate(points):
 centre=points.mean(0);_,_,basis=np.linalg.svd(points-centre,full_matrices=False);p=(points-centre)@basis[:2].T
 def cross(a,b):return a[0]*b[1]-a[1]*b[0]
 area=sum(cross(p[i],p[(i+1)%len(p)]) for i in range(len(p)))/2;sign=np.sign(area);pending=list(range(len(p)));tri=[]
 while len(pending)>3:
  found=False
  for j,i in enumerate(pending):
   a,b,c=pending[j-1],i,pending[(j+1)%len(pending)]
   if sign*cross(p[b]-p[a],p[c]-p[b])<1e-10:continue
   if any(all(sign*cross(p[y]-p[x],p[k]-p[x])>=-1e-10 for x,y in [(a,b),(b,c),(c,a)]) for k in pending if k not in [a,b,c]):continue
   tri.append([a,b,c]);pending.pop(j);found=True;break
  assert found,'Cannot triangulate scalp loop'
 tri.append(pending);assert len(tri)==len(p)-2
 covered=sum(abs(cross(p[b]-p[a],p[c]-p[a]))/2 for a,b,c in tri);assert abs(covered-abs(area))<1e-9
 return tri

def restore(args):
 row=next(r for r in json.loads(args.metadata.read_text()) if r['game']==TARGET)
 original=Path(row['path']).read_bytes()
 caps,problems=boundary_loops(row,original)
 assert not problems,problems
 result=bytearray(original);checks=[];allowed=set();all_uv=[]
 with zipfile.ZipFile(args.catalogue) as pack:manifest=json.loads(pack.read('appearance.json'))
 entry=manifest['Models'][TARGET]
 assert sha(original)==entry['ResultHash']
 earless=bytearray(original)
 for offset,size in entry['HiddenEarRanges']:earless[offset:offset+size]=bytes(size)
 assert sha(earless)==entry['EarlessHash']
 result=bytearray(earless)
 for mesh in row['meshes']:
  loops=[c for c in caps if c['mesh']==mesh['id'] and c['lod']==mesh['lod']]
  bit=1<<row['attributes'].index('atr_top')
  slots=[p for p in mesh['parts'] if p['hidden'] and p['count'] and p['mask']&bit]
  assert len(loops)==2 and len(slots)>=2,('Expected paired scalp holes',mesh['lod'])
  for loop,slot in zip(loops,slots):
   assert len(set(loop['masks']))==1
   ids=np.array(loop['indices'])
   assert not (set(ids)&set(mesh['shapeVertices'])),'Hat morph moves scalp boundary vertices'
   uf=next(f for f in mesh['fields'] if f['usage']==4)
   for i,(a,b) in enumerate(loop['edge_vertices']):
    for source_id,cap_id in [(a,int(ids[i])),(b,int(ids[(i+1)%len(ids)]))]:
     for usage in [1,2]:
      f=next(f for f in mesh['fields'] if f['usage']==usage);assert f['type']==5
      sa=f['offset']+source_id*f['stride'];ca=f['offset']+cap_id*f['stride']
      assert original[sa:sa+4]==original[ca:ca+4],'Scalp boundary skinning seam'
     su=struct.unpack_from('<4e',original,uf['offset']+source_id*uf['stride'])[:2];cu=struct.unpack_from('<4e',original,uf['offset']+cap_id*uf['stride'])[:2]
     assert np.allclose(su,cu,atol=1e-6,rtol=0),'Scalp boundary UV seam'
   positions=np.array(loop['positions']);local=np.array(triangulate(positions));indices=ids[local]
   assert indices.size<=slot['count']
   nf=next(f for f in mesh['fields'] if f['usage']==3)
   assert nf['type']==14
   normals=np.array([struct.unpack_from('<4e',original,nf['offset']+int(i)*nf['stride'])[:3] for i in ids])
   triangles=positions[local]
   dots=np.sum(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])*normals[local].mean(1),axis=1)
   assert np.all(dots>0),('Inward scalp triangles',dots)
   edges=Counter(tuple(sorted((int(t[i]),int(t[(i+1)%3])))) for t in indices for i in range(3))
   boundary={tuple(sorted((int(ids[i]),int(ids[(i+1)%len(ids)])))) for i in range(len(ids))}
   assert {e for e,n in edges.items() if n==1}==boundary and all(n in [1,2] for n in edges.values())
   assert not (set(range(slot['offset'],slot['offset']+indices.size))&set(mesh['shapeTargets'])),'Hat morph overwrites scalp patch indices'
   at=mesh['indexBuffer']+slot['offset']*2
   result[at:at+indices.size*2]=indices.astype('<u2').tobytes();allowed.update(range(at,at+indices.size*2))
   meta=row['tableOffset']+slot['id']*16
   struct.pack_into('<II',result,meta+4,indices.size,loop['masks'][0]);allowed.update(range(meta+4,meta+12))
   uf=next(f for f in mesh['fields'] if f['usage']==4);assert uf['type']==14
   uv=np.array([struct.unpack_from('<4e',original,uf['offset']+int(i)*uf['stride'])[:2] for i in ids])
   for a,b,c in uv[local]:
    all_uv.extend([a*(1-u-v)+b*u+c*v for u in np.linspace(0,1,25) for v in np.linspace(0,1-u,25)])
   checks.append(dict(Lod=mesh['lod'],VertexIds=ids.tolist(),Positions=positions.tolist(),Normals=normals.tolist(),UV=uv.tolist(),Triangles=local.tolist(),VisibilityMask=loop['masks'][0],IndexOffset=at,MetadataOffset=meta+4,BoundarySkinningVerified=True,BoundaryUvVerified=True,HatMorphVerified=True))
 changed={i for i,(a,b) in enumerate(zip(earless,result)) if a!=b}
 assert len(result)==len(original) and changed<=allowed
 assert {c['Lod'] for c in checks}=={0,1,2} and len(checks)==6
 # The patch must sample opaque scalp texture, rather than close the geometry with transparent hair cards.
 sys.path.insert(0,str(args.converter.resolve()))
 from src.converters.tex_to_dds import write_dds_file
 dds=args.normal.with_suffix('.coverage.dds');write_dds_file(str(args.normal),str(dds))
 image=np.array(Image.open(dds).convert('RGBA'));coords=(np.array(all_uv)%1*np.array([image.shape[1],image.shape[0]])).astype(int)
 alpha=image[coords[:,1],coords[:,0],3];assert np.all(alpha==255),'Scalp patch texture has transparent samples'
 patch=recipe(bytes(earless),bytes(result));patch_name='data/'+sha(patch)+'.afpatch'
 entry.update(ScalpPatch=patch_name,ScalpHash=sha(result));manifest['Hashes'][patch_name]=sha(patch)
 temporary=args.catalogue.with_suffix('.scalp.zip')
 with zipfile.ZipFile(args.catalogue) as original_pack,zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as output:
  for info in original_pack.infolist():
   if info.filename not in ['appearance.json',patch_name]:output.writestr(info,original_pack.read(info.filename))
  output.writestr(patch_name,patch);output.writestr('appearance.json',json.dumps(manifest,indent=2,ensure_ascii=False))
 with zipfile.ZipFile(temporary) as check:assert check.testzip() is None
 temporary.replace(args.catalogue)
 report=dict(Model=TARGET,SourceHash=entry['SourceHash'],ResultHash=entry['ResultHash'],EarlessHash=entry['EarlessHash'],ScalpHash=entry['ScalpHash'],ScalpPatch=patch_name,NormalTextureSha256=sha(args.normal.read_bytes()),OpaqueSamples=len(alpha),MinimumAlpha=int(alpha.min()),ChangedBytes=len(changed),AllowedByteRanges=[[at,n] for at,n in sorted({(c['IndexOffset'],len(c['Triangles'])*6) for c in checks}|{(c['MetadataOffset'],8) for c in checks})],Checks=checks)
 args.report.write_text(json.dumps(report,indent=2)+'\n')
 print('Verified and registered both hair-115 scalp patches at all 3 LODs;',len(alpha),'opaque texture samples;',len(changed),'changed index/visibility bytes; all vertex, UV, bone and replacement-ear data preserved.')

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for name in ['catalogue','metadata','normal','converter','report']:p.add_argument('--'+name,type=Path,required=True)
 restore(p.parse_args())
