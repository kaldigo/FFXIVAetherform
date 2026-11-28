"""Prepare matched vanilla/AF fitting points and show their actual alignment."""
import csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from transfer_landmarks import read_points,read_obj
from render_af_comparison import camera
from surface_diagnostics import raster


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(mesh,points,cached,position_key):
    v,t=read_obj(mesh);names,face,bary=read_points(points)
    assert np.all((face>=0)&(face<len(t))) and bary.min()>-1e-8
    p=np.einsum('ni,nij->nj',bary,v[t[face]])
    d=np.load(cached);lookup={str(n):i for i,n in enumerate(d['names'])}
    expected=d[position_key][[lookup[n] for n in names]]
    error=float(np.linalg.norm(p-expected,axis=1).max());assert error<1e-6
    return dict(v=v,t=t,p=p,names=names,replayErrorMm=error)


def panel(meshes,view,bounds,size=(650,900)):
    width,height=size;layers=[];visible=[];projected=[]
    h,v,depth,sign,vertical_sign=camera(view);xmin,xmax,ymin,ymax=bounds
    scale=min(width/(xmax-xmin),height/(ymax-ymin))
    for m in meshes:
        layer,face,bc=raster(m['v'][m['t']],view,bounds,size)
        xy=m['p'][:,[h,v]].copy();xy[:,0]=width/2+((-1 if view=='back' else 1)*xy[:,0]-(xmin+xmax)/2)*scale;xy[:,1]=height/2-(vertical_sign*xy[:,1]-(ymin+ymax)/2)*scale
        pixel=np.rint(xy).astype(int);valid=(pixel[:,0]>=0)&(pixel[:,0]<width)&(pixel[:,1]>=0)&(pixel[:,1]<height)
        show=np.zeros(len(xy),bool)
        ids=np.flatnonzero(valid);xx,yy=pixel[ids].T;hit=face[yy,xx];good=hit>=0;ids=ids[good];xx,yy=pixel[ids].T
        surface=np.einsum('ni,nij->nj',bc[yy,xx],m['v'][m['t'][face[yy,xx]]])
        show[ids]=abs(surface[:,depth]-m['p'][ids,depth])<3.
        layers.append(layer);visible.append(show);projected.append(xy)
    bg=Image.new('RGB',size,'#182129');im=Image.blend(bg,Image.blend(*layers,.5),.38);draw=ImageDraw.Draw(im)
    for i in np.flatnonzero(visible[0]&visible[1]):draw.line([tuple(projected[0][i]),tuple(projected[1][i])],fill='#8c9a9e',width=1)
    for k,color in [(0,'#61d8ff'),(1,'#ffba65')]:
        for x,y in projected[k][visible[k]]:
            if k==0:draw.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
            else:draw.line((x-3,y,x+3,y),fill=color,width=2);draw.line((x,y-3,x,y+3),fill=color,width=2)
    return im


def run():
    out=Path('outputs/fitting-point-overlay-v1');out.mkdir(exist_ok=True)
    vf=Path('outputs/bra-postprocess-v5');af=Path(json.loads(Path('af-fitting-mesh.json').read_text())['artifacts']['af-fitting-reference.npz']['path']).parent
    sources=[dict(mesh=vf/'vanilla-body-fit.obj',points=vf/'Vanilla-BodyFit.points.json',cached=vf/'paired-landmarks-candidate.npz',key='sourcePosition'),dict(mesh=af/'AF-Fitting-Small-MediumB.obj',points=af/'AF-Fitting.points.json',cached=af/'af-fitting-landmarks.npz',key='position')]
    meshes=[load(s['mesh'],s['points'],s['cached'],s['key']) for s in sources];assert set(meshes[0]['names'])==set(meshes[1]['names'])
    order={name:i for i,name in enumerate(meshes[1]['names'])};meshes[1]['p']=meshes[1]['p'][[order[n] for n in meshes[0]['names']]];meshes[1]['names']=meshes[0]['names'];names=meshes[0]['names'];assert len(names)==948
    error=np.linalg.norm(meshes[1]['p']-meshes[0]['p'],axis=1)
    with (out/'point-differences.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['name','distance_mm','vanilla_x','vanilla_y','vanilla_z','af_x','af_y','af_z'])
        for i,name in enumerate(names):writer.writerow([name,error[i],*meshes[0]['p'][i],*meshes[1]['p'][i]])
    np.savez_compressed(out/'paired-fitting-points.npz',names=names,vanillaPosition=meshes[0]['p'],afPosition=meshes[1]['p'],distanceMm=error)
    artifacts={}
    for s,prefix in zip(sources,['Vanilla-Fitting','AF-Fitting']):
        for key,suffix in [('mesh','.obj'),('points','.points.json')]:
            dest=out/(prefix+suffix);shutil.copyfile(s[key],dest);artifacts[dest.name]=dict(path=dest.as_posix(),sha256=sha(dest))
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',22)
    for filename,size,views in [('full-point-overlay.png',(1950,1000),[('front',(-500,500,100,1490),'Front'),('back',(-500,500,100,1490),'Rear'),('side',(-500,500,100,1490),'Side')]),('local-point-overlay.png',(1950,1100),[('front',(-135,135,1130,1360),'Chest / front'),('back',(-135,135,820,1040),'Pelvis / rear'),('under',(-100,100,-130,110),'Pelvis / under')])]:
        im=Image.new('RGB',size,'#182129');draw=ImageDraw.Draw(im)
        for i,(view,bounds,title) in enumerate(views):
            im.paste(panel(meshes,view,bounds,(650,size[1]-110)),(i*650,50));draw.text((i*650+15,10),title,font=font,fill='white')
        draw.text((20,size[1]-45),'Cyan circles: vanilla   Orange crosses: AF   Lines: paired points   Same coordinates; no alignment or wrap',font=font,fill='white');im.save(out/filename)
    worst=np.argsort(error)[-12:][::-1]
    report=dict(pairs=len(names),vanillaMesh=sources[0]['mesh'].as_posix(),afMesh=sources[1]['mesh'].as_posix(),coordinateTransform='None; same world millimetres',pointReplayMaxErrorMm=[m['replayErrorMm'] for m in meshes],distanceMm=dict(median=float(np.median(error)),p95=float(np.percentile(error,95)),maximum=float(error.max()),rms=float(np.sqrt(np.mean(error**2)))),withinMm={str(k):int((error<=k).sum()) for k in [1,3,5,10,20]},largestDifferences=[dict(name=names[i],distanceMm=float(error[i]),vanilla=meshes[0]['p'][i].tolist(),af=meshes[1]['p'][i].tolist()) for i in worst],note='Original paired addresses evaluated on each current mesh. No nearest projection, point correction, mesh change or wrap. Visibility uses each mesh independently; hidden points are not drawn.',artifacts=artifacts)
    (out/'point-overlay-report.json').write_text(json.dumps(report,indent=2)+'\n')
    manifest=dict(role='Read-only fitting point comparison',report=(out/'point-overlay-report.json').as_posix(),sources=[{k:str(v) for k,v in s.items()} for s in sources],sourceHashes=[{k:sha(s[k]) for k in ['mesh','points','cached']} for s in sources],artifacts=artifacts)
    Path('fitting-point-overlay.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['pairs','pointReplayMaxErrorMm','distanceMm','withinMm','largestDifferences']},indent=2))


if __name__=='__main__':run()
