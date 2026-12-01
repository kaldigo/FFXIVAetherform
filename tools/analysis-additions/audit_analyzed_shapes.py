import json
from pathlib import Path
import numpy as np
from reference_surface import load_snapshot,field
r=Path.cwd();b=r/'outputs/live-analysis-failure-20261201';reports=[]
def mapped(q,old,new):
 e,f=old[1]-old[0],old[2]-old[0];u,v=new[1]-new[0],new[2]-new[0];n,m=np.cross(e,f),np.cross(u,v);basis=np.column_stack((e,f,n/np.linalg.norm(n)));coeff=np.linalg.solve(basis,q-old[0]);return new[0]+coeff[0]*u+coeff[1]*v+coeff[2]*np.sqrt(np.linalg.norm(m)/np.linalg.norm(n))*m/np.linalg.norm(m)
for model,native in [('c0201e6264_top',b/'analyzed-shape-fix/c0201e6264_top'),('c0201e0824_dwn',b/'local-rebuilds/c0201e0824_dwn/native')]:
 job=json.loads((native/'payload.json').read_text());report=json.loads((native/'native-report.json').read_text());ss,raw,meshes=load_snapshot(r.parent/'.work/runtime-analysis-additions-20261201/assets'/(model+'.json'));os,obuf,omeshes=load_snapshot(b/'fixed-snapshots'/(model+'-shapes-fixed.json'));worst=0.;corners=0;new_vertices=0
 for draw in job['meshes']:
  mid=draw['mesh'];mesh=next(m for m in meshes if m['id']==mid);om=next(m for m in omeshes if m['id']==mid);rest=field(raw,mesh,0)[:,:3]*1000;ix=np.frombuffer(raw,'<u2',mesh['indexCount'],mesh['indexOffset']).reshape(-1,3);p=job['nativePositions'][str(mid)];fitted={i:np.array(q) for i,q in enumerate(p) if q is not None};source_shapes={};sums={}
  for sh in ss['tables']['Shapes']:
   for sm in ss['tables']['ShapeMeshes'][sh['ShapeMeshStartIndex'][0]:sh['ShapeMeshStartIndex'][0]+sh['ShapeMeshCount'][0]]:
    if sm['MeshIndexOffset']!=mesh['startIndex']:continue
    source_shapes[sh['ShapeName']]={v['BaseIndicesIndex']:v['ReplacingVertexIndex'] for v in ss['tables']['ShapeValues'][sm['ShapeValueOffset']:sm['ShapeValueOffset']+sm['ShapeValueCount']]}
  for occurrence,replacement in set((a,v) for s in source_shapes.values() for a,v in s.items()):
   if p[replacement] is not None:continue
   tri=ix[occurrence//3];old=rest[tri];new=np.array([fitted[int(i)] for i in tri]);area=np.linalg.norm(np.cross(old[1]-old[0],old[2]-old[0]));q=mapped(rest[replacement],old,new);sums.setdefault(replacement,[]).append((q,area))
  for i,rows in sums.items():fitted[i]=np.average([q for q,w in rows],axis=0,weights=[w for q,w in rows])
  new_vertices+=len(sums);faces={f['id']:f for f in draw['faces']};order=[faces[f['face']] for f in report['faceOrder'] if f['mesh']==mid];actual=field(obuf,om,0)[:,:3]*1000
  for sh in os['tables']['Shapes']:
   for sm in os['tables']['ShapeMeshes'][sh['ShapeMeshStartIndex'][0]:sh['ShapeMeshStartIndex'][0]+sh['ShapeMeshCount'][0]]:
    if sm['MeshIndexOffset']!=om['startIndex']:continue
    source=source_shapes[sh['ShapeName']]
    for val in os['tables']['ShapeValues'][sm['ShapeValueOffset']:sm['ShapeValueOffset']+sm['ShapeValueCount']]:
     slot=val['BaseIndicesIndex'];vertex=order[slot//3]['corners'][slot%3];ids=ix[vertex['nativeFace']];alt=[source.get(3*vertex['nativeFace']+k,int(ids[k])) for k in range(3)];delta=sum(vertex['bary'][k]*(fitted[int(alt[k])]-fitted[int(ids[k])]) for k in range(3));expected=np.array(vertex['positionMm'])+delta;worst=max(worst,float(np.linalg.norm(actual[val['ReplacingVertexIndex']]-expected)));corners+=1
 assert worst<.01,(model,worst)
 reports.append(dict(model=model,analyzedReplacementVertices=new_vertices,shapeOccurrencesChecked=corners,maximumIndependentPositionErrorMm=worst,noLegacyShapePositionFallback=report['legacyShapePositionFallback'] is False,orderedSubmeshRanges=report['submeshIndexRangesOrdered']))
(b/'analyzed-shape-fix/independent-shape-audit.json').write_text(json.dumps(reports,indent=2)+'\n');print(json.dumps(reports,indent=2))
