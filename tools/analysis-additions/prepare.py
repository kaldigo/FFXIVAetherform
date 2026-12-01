import os,sys,json,importlib.util,shutil
from pathlib import Path
root=Path.cwd();sys.path[:0]=[str(root/'.work/garment-source/density-python'),str(root/'.work/body-map-deps'),str(root/'.work/garment-source')]
import numpy as np
import describe
base=root/'.work/runtime-analysis-additions-20261201';base.mkdir(exist_ok=True)
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
c=module('fresh_corpus',root/'FFXIVAetherform/tools/garment-identification/corpus-run.py')
c.ROOT=base/'preparation';c.ROOT.mkdir(exist_ok=True)
shutil.copytree(root/'.work/garment-source/full-167/frozen-tools',c.ROOT/'frozen-tools',dirs_exist_ok=True)
shutil.copytree(root/'.work/garment-source/full-167/heads',c.ROOT/'heads',dirs_exist_ok=True)
r=next(r for r in json.loads((root/'.work/garment-source/race-audit/models.json').read_text()) if r['key']=='c0201e6264_top')
r={'p':str(root/'.work/garment-source/race-audit/mdl/c0201e6264_top.mdl'),'ms':[dict(material=m['material'],count=m['vc'],start=m['start'],ix=m['ix'],n=m['ic'],fields=[dict(usage=f['usage'],type=f['type'],offset=f['off'],stride=f['stride']) for f in m['fields']],bones=m['bones'],parts=m['parts']) for m in r['meshes']],**{k:r[k] for k in ['shapes','shapeMeshes','shapeValues']}}
raw={Path(v['p']).stem:v for v in json.loads((root/'.work/garment-source/raw.json').read_text())};raw['c0201e6264_top']=r
tris=[];kinds=[]
for key,row in raw.items():
 if key.startswith('c0201e0000_') and Path(row['p']).parent.resolve()==(root/'.work/garment-source').resolve():
  buf=Path(row['p']).read_bytes()
  for m in row['ms']:
   p,t,*_=describe.fields(m,buf);tris.append(p[t]);kinds.append(np.full(len(t),int('b0001_' not in m['material'])))
profile,(t,ids)=describe.describe(r,describe.Body(np.concatenate(tris),np.concatenate(kinds)))
profile.update(bodyReference='direct',itemAliases=[dict(name='Alternative Ruffled Dress',row=0)])
np.savez_compressed(root/'.work/garment-source/c0201e6264_top.npz',t=t,ids=ids)
case=dict(model='c0201e6264_top',name='Alternative Ruffled Dress',sourceSha256=profile['sourceSha256'],source=r['p'],aliases=['Alternative Ruffled Dress'],race='c0201',slot='top',cohort='initial four',reference='direct',deliveryScope='female',densityScope='AF top/bottom spatial area budget',referenceScope='direct stock')
(base/'dress-profile.json').write_text(json.dumps(profile,indent=2));(base/'dress-case.json').write_text(json.dumps(case,indent=2))
print('Prepared profile',len(profile['regions']),'regions',flush=True)
result=c.run_case(case,profile,raw)
print(json.dumps(result),flush=True)
