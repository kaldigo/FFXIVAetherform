"""Matched comparisons of native 2B, shape-protected reconstruction and offset refit."""
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from redo_two_b_offsets import OUT,OLD,SNAPSHOT
from reconstruct_gear_normals import GearNormalField
from reference_surface import areas,unit
from clean_reference import normals
from surface_diagnostics import raster
from mesh_crossings import crossing_pairs
from inspect_lower_intersections import intersection
import build_hybrid_uv_map as h

def run():
    s=np.load(OLD/'reconstruction/source-reference.npz');old=np.load(OLD/'reconstruction/normal-map-reference.npz');g=np.load(OUT/'reconstruction/normal-map-reference.npz');prior=np.load(OLD/'geometry-filtered.npz');new=np.load(OUT/'offset-refit.npz');a=np.load(OUT/'attachments.npz');p=g['position'];t=g['triangles'];field=GearNormalField(s,SNAPSHOT,OLD/'assets');palette=np.array([[111,173,195],[220,180,115],[83,111,151]]);color=palette[g['sourceMaterial'][g['sourceFace']]];source_color=palette[s['sourceMaterial']];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    reconstruction=[('Original / actual normals',s['sourcePosition'],None,field.sample,source_color),('Previous 4x reconstruction',old['position'][t],normals(old['position'],t)[t],None,color),('New / native shape fixed',p[t],normals(p,t)[t],None,color)]
    fitted=[('New vanilla reconstruction',p[t],normals(p,t)[t],None,color),('Previous / skin projected',prior['position'][t],normals(prior['position'],t)[t],None,color),('New / offsets retained',new['position'][t],normals(new['position'],t)[t],None,color)]
    rows=[('front',(-180,180,790,1000),'Front',350),('back',(-180,180,790,1000),'Rear',350),('side',(-125,135,790,930),'Side',300)]
    for name,columns in [('stocking-reconstruction-comparison.png',reconstruction),('offset-refit-comparison.png',fitted)]:
        im=Image.new('RGB',(1800,1170),'#18202a');draw=ImageDraw.Draw(im);y=0
        for view,bounds,label,height in rows:
            for col,(title,tri,normal,sampler,colors)in enumerate(columns):
                layer,_,_=raster(tri,view,bounds,(600,height),vertex_normals=normal,normal_sampler=sampler,face_colors=colors);im.paste(layer,(col*600,y+35));draw.text((col*600+12,y+7),label+' / '+title,font=font,fill='white')
            y+=height+35
        draw.text((15,1120),'Teal: gear skin. Gold: briefs/bands. Source normal-map strength unchanged; fresh geometry normals in rebuilt columns.',font=font,fill='white');im.save(OUT/name)
    im=Image.new('RGB',(1560,1500),'#18202a');draw=ImageDraw.Draw(im)
    for row,view in enumerate(['front','back']):
        for col,(label,vertices)in enumerate([('Previous AF trial',prior['position']),('New AF offset trial',new['position'])]):
            layer,_,_=raster(vertices[t],view,(-190,190,130,1070),(780,690),vertex_normals=normals(vertices,t)[t],face_colors=color);im.paste(layer,(col*780,row*740+40));draw.text((col*780+15,row*740+10),view+' / '+label,font=font,fill='white')
    im.save(OUT/'full-refit-comparison.png')
    # Compare the same shared skin/panty edge IDs across stages. These are
    # UV attachment checks, not an unconstrained nearest-body fit score.
    skinface=g['group']=='legs_skin';skin_edges=set(map(tuple,np.sort(t[skinface][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)));cloth_edges=set(map(tuple,np.sort(t[g['group']=='legs_gear_1'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)));edges=np.array(sorted(skin_edges&cloth_edges));opening=np.unique(edges[p[edges].mean(1)[:,1]>850]);fixed=opening[a['uvBackedVertex'][opening]]
    cuff_skin=np.zeros(len(p),bool);cuff_skin[np.unique(t[skinface])]=True;cuff_skin&=(g['nativeFlatControlPosition'][:,1]>815)&(g['nativeFlatControlPosition'][:,1]<855);native=np.intersect1d(np.flatnonzero(cuff_skin),g['fixedNativeVertex']);native_position=g['nativeFlatControlPosition'][native]
    norm=unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]));angles=[];weights=[]
    for sample in [[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]]:
        bc=np.einsum('i,fij->fj',sample,g['sourceBarycentric']);target=field.sample(g['sourceFace'],bc);angles.extend(np.degrees(np.arccos(np.clip(np.sum(norm*target,axis=1),-1,1))));weights.extend(areas(g['nativeFlatControlPosition'][t]))
    angles=np.array(angles);weights=np.array(weights);ref=np.load(h.AF);mean_area=areas(ref['position'][ref['triangles'][ref['group']=='legs']]).mean()
    report=dict(reconstructedAfDensityFactor=float(len(t)/areas(p[t]).sum()*mean_area),resizedAfDensityFactor=float(len(t)/areas(new['position'][t]).sum()*mean_area),originalCuffSkinControlVertices=len(native),previousCuffControlMovementMm=h.stats(np.linalg.norm(old['position'][native]-native_position,axis=1)),newCuffControlMovementMm=h.stats(np.linalg.norm(p[native]-native_position,axis=1)),uvBackedPantyOpeningVertices=len(fixed),uvOpeningFinalPositionErrorMm=h.stats(np.linalg.norm(new['position'][fixed]-a['unfilteredPosition'][fixed],axis=1)),retainedOpeningOffsetMagnitudeMm=h.stats(np.linalg.norm(a['sourceOffset'][fixed],axis=1)),heldOutAreaWeightedNormalRmsDegrees=float(np.sqrt(np.average(angles**2,weights=weights))),geometry={})
    for label,vertices in [('reconstruction',p),('offsetRefit',new['position'])]:
        pairs=crossing_pairs(vertices[t],vertices[t],self_faces=t);np.save(OUT/(label+'-inclusive-crossings.npy'),pairs);area=areas(vertices[t]);report['geometry'][label]=dict(collapsedTriangles=int((area<1e-9).sum()),inclusiveIntersectionPairs=len(pairs));print(label,'inclusive crossings',len(pairs),flush=True)
        if len(pairs):
            kinds={};depth=[];centres=vertices[t[pairs]].mean((1,2))
            for f,g in pairs:
                evidence=intersection(vertices[t[f]],vertices[t[g]]);kind=evidence['kind'];kinds[kind]=kinds.get(kind,0)+1;depth.append(evidence.get('maximumFaceInteriorDepthMm',0))
            report['geometry'][label].update(intersectionClasses=kinds,maximumInteriorDepthMm=max(depth),pairCentreBoundsMm=[centres.min(0).tolist(),centres.max(0).tolist()])
    (OUT/'comparison-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':run()
