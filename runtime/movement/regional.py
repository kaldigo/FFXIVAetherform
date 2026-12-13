"""Compose the selected regional profiles in one native file per race."""
from pathlib import Path
import numpy as np
import json, hashlib, struct, argparse
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
catalog=read(ROOT/'manifest.json')
config=catalog['regional']
STYLE=config['coefficients']
ALLOWED=config['choices']
canonical=config['reference']
def sha(b):return hashlib.sha256(b).hexdigest()
def reg(b):
 for p,r in [('j_mune','breasts'),('iv_c_mune','breasts'),('ya_shiri_phys','butt'),('ya_daitai_phys','thighs'),('iv_kyokin','chest'),('iv_shiri','butt'),('iv_daitai','thighs'),('iv_fukubu','stomach'),('ya_fukubu','stomach'),('iv_funya','genitals'),('iv_ochinko','genitals'),('iv_kintama','genitals'),('iv_kougan','genitals')]:
  if b.startswith(p):return r
def records(raw):
 base=struct.unpack_from('<I',raw,12)[0]+4
 for i in range(struct.unpack_from('<I',raw,base-4)[0]):
  h=base+72*i
  for j in range(raw[h+2]):
   c=base+struct.unpack_from('<I',raw,h+48)[0]+48*j
   nodes=[]
   for k in range(struct.unpack_from('<H',raw,c+2)[0]):
    n=base+struct.unpack_from('<I',raw,c+44)[0]+84*k
    bone=raw[n:n+32].split(b'\0')[0].decode()
    nodes.append((n,bone,reg(bone)))
   regions={r for _,_,r in nodes if r}
   if regions:
    if len(regions)!=1:raise ValueError(('mixed chain',regions))
    yield c,nodes,next(iter(regions))
def metrics(m):
 p=m['positions'];tri=m['triangles'];w=m['weights']
 a=np.zeros(len(p))
 area=np.linalg.norm(np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]]),axis=1)/6
 np.add.at(a,tri,np.repeat(area[:,None],3,axis=1))
 result={}
 for r in ALLOWED:
  cols=[i for i,n in enumerate(m['bones']) if str(n)==r]
  if not cols:continue
  influence=np.minimum(w[:,cols].sum(1),1)
  measure=a*influence
  if measure.sum()<1e-7:continue
  center=np.average(p,axis=0,weights=measure)
  # Approximate surface gain. Each side is measured separately to avoid counting spacing as tissue size.
  side=[]
  for sign in [-1,1]:
   mw=measure*(p[:,0]*sign>=0)
   if mw.sum()>1e-7:
    c=np.average(p,axis=0,weights=mw)
    side.append(float(np.sqrt(np.average(((p-c)**2).sum(1),weights=mw))))
  result[r]=dict(radius_mm=float(np.mean(side)),weighted_area_mm2=float(measure.sum()),mean_influence=float(np.sum(a*influence**2)/measure.sum()))
 return result
def patch(raw,profiles,met):
 reference=canonical
 b=bytearray(raw);edits=[];missing=[]
 for c,nodes,r in records(raw):
  if r=='breasts' or r not in profiles:continue
  style=profiles[r]
  damp,speed=STYLE[style]
  size=np.clip(met.get(r,reference.get(r,{})).get('radius_mm',1)/reference.get(r,{}).get('radius_mm',1),.65,1.6)
  gain=np.clip(met.get(r,reference.get(r,{})).get('mean_influence',1)/reference.get(r,{}).get('mean_influence',1),.5,2)
  # Bounded first-pass size response. Coefficients require game calibration.
  rate=float(size**-.25)
  damping=float(np.clip(damp*rate*gain,.001,1))
  if style=='Off':
   # Fully animated nodes bypass secondary-motion blending.
   for n,bone,nr in nodes:struct.pack_into('<f',b,n+36,1.)
  else:
   struct.pack_into('<f',b,c+4,damping)
   struct.pack_into('<f',b,c+8,float((4. if r in ['breasts','chest','thighs'] else 1.)*speed*size**.75/gain))
  edits.append(dict(chain_byte=c,region=r,style=style,size_ratio=float(size),weight_gain=float(gain),damping=damping if style!='Off' else None))
 # Byte-level proof that positional targets, gravity, constraints and unrelated chains are intact.
 mask=bytearray(len(b))
 for c,nodes,r in records(raw):
  if profiles.get(r,'Natural')=='Off':
   for n,_,_ in nodes:mask[n+36:n+40]=bytes([1])*4
  else:mask[c+4:c+12]=bytes([1])*8
 assert all(x==y or mask[i] for i,(x,y) in enumerate(zip(raw,b)))
 return bytes(b),edits


def measure(folder):
    positions=[]; triangles=[]; weights=[];offset=0
    for name in ['body','attachment']:
        path=folder/(name+'.npz')
        if name=='attachment' and not path.exists():continue
        with np.load(path) as m:
            p=m['positions']
            positions.append(p)
            triangles.append(m['triangles'].astype(np.int64)+offset)
            offset+=len(p)
            w=np.zeros((len(p),len(ALLOWED)))
            for i,bone in enumerate(m['bones']):
                zone=reg(str(bone))
                if zone in ALLOWED:w[:,list(ALLOWED).index(zone)]+=m['weights'][:,i]
            weights.append(w)
    result=metrics(dict(positions=np.vstack(positions),triangles=np.vstack(triangles),weights=np.vstack(weights),bones=list(ALLOWED)))
    marker=folder/'stomach-mode.json'
    if marker.exists() and read(marker)['mode']=='Gentle' and 'stomach' in result:
        # Keep controller tuning at Derived values when only the skin response changes.
        result['stomach']['mean_influence']*=2
    return result

def sources(body,selection,styles):
    if body=='female':
        return catalog['routes'][selection['breast']['size']][styles.get('breasts','Natural')]
    if body not in ('standard','highlander','hr3'):raise ValueError(body)
    group=('standard' if body=='highlander' else body)+'-'+selection['State']
    if body=='hr3' and selection['Stomach']=='Rounded':group+='-rounded'
    return {g:p for g,p in config['templates'][group].items() if body=='hr3' or ('/c0301/' in g)==(body=='highlander')}

def compose(body,selection,met,styles,race):
    for zone,style in styles.items():
        if zone not in ALLOWED or style not in ALLOWED[zone]:raise ValueError((zone,style))
    paths=sources(body,selection,styles)
    match=[(k,v) for k,v in paths.items() if k.split('/')[2]==race]
    if len(match)!=1:raise ValueError((body,race))
    game,path=match[0]
    raw=(ROOT/path).read_bytes()
    if sha(raw)!=Path(path).stem:raise ValueError(path)
    present={r for _,_,r in records(raw)}
    if body=='female':present.add('breasts')
    available=present.intersection(met)
    if body=='female':available.add('breasts')
    unsupported=set(styles)-available
    if unsupported:raise ValueError(('Missing driver or weights',sorted(unsupported)))
    selected={r:styles.get(r,'Natural') for r in sorted(available)}
    data,edits=patch(raw,selected,met)
    return game,data,dict(selected=selected,unavailable=sorted(set(ALLOWED)-available),edits=edits)

def resolve(body,folder,styles,race):
    folder=Path(folder)
    return compose(body,read(folder/'selection.json'),measure(folder),styles,race)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('body',choices=['female','standard','highlander','hr3'])
    parser.add_argument('resolved',type=Path)
    parser.add_argument('race')
    parser.add_argument('profiles',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    game,data,audit=resolve(args.body,args.resolved,read(args.profiles),args.race)
    with args.output.open('xb') as f:f.write(data)
    print(json.dumps(dict(game=game,sha256=sha(data),**audit),indent=2))
