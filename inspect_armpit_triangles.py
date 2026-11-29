"""Read-only diagnosis of the 12 V4 armpit orientation flags against vanilla 4x."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import build_hybrid_uv_map as h
from align_uv_boundaries import cross2
from clean_reference import normals
from refine_hybrid_uv_map import KEYS

OUT=Path('outputs/armpit-triangle-audit-v1')
SOURCE=Path('outputs/aligned-corner-map-v4/mapping.npz')

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    m=np.load(SOURCE);vf=np.load(h.VF);af=np.load(h.AF);registration=np.load('outputs/uv-boundary-alignment-v1/registered-donors.npz');original=np.load('outputs/summer-uv-review/requested-donor-uv-arrays.npz')
    previous=json.loads(Path('outputs/aligned-corner-map-v4/report.json').read_text());flags=np.array(previous['orientationScreenFlags'],int)
    paths=[SOURCE,h.VF,h.AF,Path('outputs/aligned-corner-map-v4/report.json'),Path('outputs/uv-boundary-alignment-v1/registered-donors.npz'),Path('outputs/summer-uv-review/requested-donor-uv-arrays.npz')]+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.obj'))+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.json'))
    hashes={str(path):h.sha(path)for path in paths}
    p=m['mappedPosition'];t=m['triangles'];v=af['position'];vp=vf['position'];vt=vf['triangles'];face=m['vanillaFace'];bary=m['vanillaBary'];aligned=m['alignedUv'];native=m['lockedNativeCornerVertex'];guide=m['donorGuidedVertex'];owner=m['donor']
    flat,uv,valid=h.native_material_surface(vf);valid&=(vf['originalWorkingFace']>=0)&np.char.endswith(vf['group'],'_skin')
    vn=normals(vp,vt);rows=[]
    for f in flags:
        ids=t[f];q=p[ids];cross=np.cross(q[1]-q[0],q[2]-q[0]);length=np.linalg.norm(cross);n=cross/length
        corner_normal=np.einsum('ni,nij->nj',bary[ids],vn[vt[face[ids]]]);corner_normal/=np.linalg.norm(corner_normal,axis=1)[:,None]
        recovered=np.einsum('ni,nij->nj',bary[ids],uv[face[ids]])
        can_recover=valid[face[ids]];expected_area=float(cross2(aligned[f,1]-aligned[f,0],aligned[f,2]-aligned[f,0])/2)
        actual_area=float(cross2(recovered[1]-recovered[0],recovered[2]-recovered[0])/2) if can_recover.all() else None
        original_area=np.linalg.norm(np.cross(v[ids[1]]-v[ids[0]],v[ids[2]]-v[ids[0]]))/2
        long=max(np.linalg.norm(q[i]-q[j])for i,j in [(0,1),(1,2),(2,0)])
        rows.append(dict(face=int(f),vertices=ids.tolist(),cornerKinds=['native' if native[i] else 'donor_proxy' if guide[i] else 'local_estimate' for i in ids],
            cornerSources=['stock' if native[i] else KEYS[owner[i]] if owner[i]>=0 else 'grid' for i in ids],
            cornerPositionMm=q.tolist(),native4xFaces=face[ids].tolist(),native4xGroups=vf['group'][face[ids]].tolist(),native4xBarycentric=bary[ids].tolist(),
            cornerSurfaceReplayMaxMm=float(np.linalg.norm(q-np.einsum('ni,nij->nj',bary[ids],vp[vt[face[ids]]]),axis=1).max()),
            facetToSurfaceCornerNormalDot=(corner_normal@n).tolist(),mappedAreaMm2=float(length/2),sourceAfAreaMm2=float(original_area),minimumAltitudeMm=float(length/long),
            expectedAlignedUv=aligned[f].tolist(),recoveredVanillaUv=recovered.tolist() if can_recover.all() else [r.tolist() if ok else None for r,ok in zip(recovered,can_recover)],
            recoveredUvAvailable=can_recover.tolist(),expectedSignedUvArea=expected_area,recoveredSignedUvArea=actual_area,
            uvCornerOrderReversed=bool(expected_area*actual_area<0) if actual_area is not None else None,
            classification='UV order reversed; near-collinear sliver' if actual_area is not None and abs(actual_area/expected_area)<.02 else 'UV order reversed' if actual_area is not None and expected_area*actual_area<0 else 'Opposed local surface normals; cloth-derived corner has no native skin UV'))
    donors=[]
    for vertex in np.unique(t[flags]):
        if not guide[vertex]:continue
        occurrence=np.argwhere(t==vertex)[0];f,c=occurrence;key=KEYS[owner[vertex]];q=aligned[f,c]
        df,db=h.addresses(registration[key+'_uv'],q[None]);assert df[0]>=0
        registered=db[0]@registration[key+'_p'][df[0]];raw=db[0]@original[key+'_p'][df[0]]
        mapped,mf,mb,distance=h.bind(registered[None],vp,vt,vf['group'],np.array(['top']),flat)
        rawmap,rf,rb,rawdistance=h.bind(raw[None],vp,vt,vf['group'],np.array(['top']),flat)
        assert np.linalg.norm(mapped[0]-p[vertex])<1e-8
        fs=np.flatnonzero((vf['group']=='top_skin')&valid);expected_face,_=h.addresses(uv[fs],q[None])
        recovered=bary[vertex]@uv[face[vertex]] if valid[face[vertex]] else None
        # Determine which donor triangle corners were constrained by stock
        # UV observations during registration. This exposes interpolation
        # across a native-coverage cut, not a discontinuity in donor aliases.
        corner_reference,corner_known=h.locate(original['stock_top_uv'],registration[key+'_uv'][df[0]],original['stock_top_p'])
        donors.append(dict(vertex=int(vertex),source=key,alignedUv=q.tolist(),hasDirectNativeReference=bool(expected_face[0]>=0),
            targetGroup=str(vf['group'][face[vertex]]),targetHasRetainedNativeUv=bool(valid[face[vertex]]),recoveredNativeUv=None if recovered is None else recovered.tolist(),
            uvDisplacementFromIntended=None if recovered is None else (recovered-q).tolist(),uvDisplacementPixels2048=None if recovered is None else float(np.linalg.norm(recovered-q)*2048),
            registeredDonorPositionMm=registered.tolist(),originalDonorMaterialSampleMm=raw.tolist(),registrationShiftMm=float(np.linalg.norm(registered-raw)),
            nearestFlatProjectionDistanceMm=float(distance[0]),originalDonorProjectionDistanceMm=float(rawdistance[0]),originalDonorProjectionGroup=str(vf['group'][rf[0]]),
            flatBindingFace=int(mf[0]),flatBindingBarycentric=mb[0].tolist(),donorTriangle=int(df[0]),donorTriangleBarycentric=db[0].tolist(),donorTriangleCornerStockUvSupport=corner_known.tolist()))
    recovered_donors=[r for r in donors if r['targetHasRetainedNativeUv']]
    report=dict(role='Read-only armpit corner/surface diagnosis',inputHashes=hashes,flaggedFaces=flags.tolist(),faceCount=len(flags),donorCornerVertices=len(donors),
        nativeUvOrderVerifiedFaces=sum(r['uvCornerOrderReversed'] is True for r in rows),facesWithoutFullNativeUvInverse=sum(r['uvCornerOrderReversed'] is None for r in rows),
        allFlaggedFacesMixNativeAndLunar=all('native' in r['cornerKinds'] and 'lunar_top' in r['cornerSources'] for r in rows),
        donorVerticesLandingInKnownNativeSkin=len(recovered_donors),donorVerticesLandingOnClothDerivedSurface=len(donors)-len(recovered_donors),
        donorKnownSkinUvShiftPixels2048=h.stats([r['uvDisplacementPixels2048']for r in recovered_donors]),
        collapsedFaces=sum(r['mappedAreaMm2']<1e-9 for r in rows),faces=rows,donorBindings=donors,
        finding='Native UV corner bindings are correct. The donor-only lookup uses a registered coarse garment-body sample and nearest projection onto the flat vanilla carrier, then evaluates its 4x lineage. That route has no constraint keeping the donor corner on the unobserved side of the native coverage boundary. Eight donor vertices land back inside already UV-mapped native skin, reversing the shared corner order; ten faces prove this in the native surface UV chart, including two compressed slivers. The two remaining faces include cloth-derived corners without a native UV inverse, but their facet normals oppose all three local surface normals. These are real join folds, not lighting or an ordinary flat-face/smooth-surface gap.',
        correctionLocation='Correct donor-to-vanilla registration/UV continuation at the native coverage interface, then redo the donor lookup. Preserve native bindings and the centreline. Do not clear this by averaging corner XYZs or loosening exact native corner constraints.',
        scope='Diagnostic only. No mesh, UV correction, corner binding or accepted/wrap artifact changed.')
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    recovered_array=np.array([[point if point is not None else [np.nan,np.nan]for point in row['recoveredVanillaUv']]for row in rows])
    np.savez_compressed(OUT/'diagnostics.npz',flagFaces=flags,expectedUv=aligned[flags],recoveredUv=recovered_array,cornerHasNativeUv=np.array([r['recoveredUvAvailable']for r in rows]),
        cornerPosition=p[t[flags]],native4xCornerFace=face[t[flags]],native4xCornerBary=bary[t[flags]])
    draw_uv_comparison(m,vf,uv,valid,8768)
    draw_surface_comparison(m,vf,flags)
    assert all(h.sha(path)==value for path,value in hashes.items())
    print(json.dumps({k:report[k]for k in ['faceCount','donorCornerVertices','nativeUvOrderVerifiedFaces','facesWithoutFullNativeUvInverse','allFlaggedFacesMixNativeAndLunar','donorVerticesLandingInKnownNativeSkin','donorVerticesLandingOnClothDerivedSurface','donorKnownSkinUvShiftPixels2048','collapsedFaces']},indent=2),flush=True)

def draw_uv_comparison(m,vf,uv,valid,f):
    t=m['triangles'];ids=t[f];expected=m['alignedUv'][f];actual=np.einsum('ni,nij->nj',m['vanillaBary'][ids],uv[m['vanillaFace'][ids]])
    allp=np.r_[expected,actual];lo=allp.min(0)-.002;hi=allp.max(0)+.002
    fs=np.flatnonzero(valid&(vf['group']=='top_skin')&(uv.min(1)<=hi).all(1)&(uv.max(1)>=lo).all(1))
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',22);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18)
    im=Image.new('RGB',(1500,720),'#18202a');draw=ImageDraw.Draw(im)
    for col,(label,points,color) in enumerate([('Intended corner UV order',expected,'#77e4bb'),('Actual locations on vanilla 4x',actual,'#ff8e9c')]):
        layer=Image.new('RGB',(730,560),'#18202a');d=ImageDraw.Draw(layer);scale=min(650/(hi[0]-lo[0]),490/(hi[1]-lo[1]))
        def xy(q):return 365+(q[0]-(lo[0]+hi[0])/2)*scale,280+(q[1]-(lo[1]+hi[1])/2)*scale
        for tri in uv[fs]:d.polygon([xy(q)for q in tri],fill='#294755')
        d.line([xy(q)for q in points]+[xy(points[0])],fill=color,width=3)
        d.line([xy(expected[0]),xy(expected[2])],fill='#e2edf0',width=3)
        for c,vertex in enumerate(ids):
            x,y=xy(points[c]);native=m['lockedNativeCornerVertex'][vertex];pointcolor='#74d8ff' if native else '#ffc077'
            d.ellipse((x-6,y-6,x+6,y+6),fill=pointcolor)
            dx,dy=[(-85,-30),(10,15),(10,12)][c];d.text((x+dx,y+dy),str(vertex),font=font,fill=pointcolor)
        if col==1:
            a,b=xy(expected[1]),xy(actual[1]);d.ellipse((a[0]-6,a[1]-6,a[0]+6,a[1]+6),outline='#ffc077',width=2);d.line([a,b],fill='#ffc077',width=2)
            direction=np.array(b)-a;direction/=np.linalg.norm(direction);perp=np.array([-direction[1],direction[0]])
            d.polygon([b,tuple(np.array(b)-12*direction+5*perp),tuple(np.array(b)-12*direction-5*perp)],fill='#ffc077')
            d.text((a[0]-110,a[1]+25),'Intended donor UV',font=small,fill='#ffc077')
        im.paste(layer,(col*750+10,70));draw.text((col*750+15,20),label+' / face '+str(f),font=font,fill='white')
    draw.text((15,640),'Shaded: retained native UV coverage. Blue corners remain fixed. Orange: Lunar donor corner 1177.',font=font,fill='white')
    draw.text((15,678),'The donor corner crosses the white native edge. Triangle order reverses in the surface UV chart.',font=font,fill='white')
    im.save(OUT/'corner-order-on-vanilla.png')

def draw_surface_comparison(m,vf,flags):
    p=m['mappedPosition'];t=m['triangles'];vp=vf['position'];vt=vf['triangles'];right=flags[p[t[flags]].mean(1)[:,0]>0]
    ids=np.unique(t[right]);q=p[ids];patch=np.isin(t,ids).any(1)
    for _ in range(1):patch|=np.isin(t,np.unique(t[patch])).any(1)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);im=Image.new('RGB',(1500,1160),'#18202a');draw=ImageDraw.Draw(im)
    for row,(view,axes,name) in enumerate([('front',[0,1],'Front / X-Y'),('side',[2,1],'Side / Z-Y')]):
        coords=q[:,axes];lo=coords.min(0)-[7,5];hi=coords.max(0)+[7,5];bounds=(lo[0],hi[0],lo[1],hi[1]);size=(750,470);scale=min(size[0]/(hi[0]-lo[0]),size[1]/(hi[1]-lo[1]))
        for col,(label,points,faces) in enumerate([('Vanilla 4x surface',vp,vt),('Mapped AF patch',p,t[patch])]):
            layer,_,_=h.raster(points[faces],view,bounds,size,vertex_normals=h.safe_normals(points,faces)[faces]);d=ImageDraw.Draw(layer)
            def xy(point):return 375+(point[axes[0]]-(lo[0]+hi[0])/2)*scale,235-(point[axes[1]]-(lo[1]+hi[1])/2)*scale
            for face in right:d.line([xy(a)for a in p[t[face]]]+[xy(p[t[face,0]])],fill='#ff8094',width=2)
            for vertex in ids:
                x,y=xy(p[vertex]);color='#74d8ff' if m['lockedNativeCornerVertex'][vertex] else '#ffc077';d.ellipse((x-4,y-4,x+4,y+4),fill=color)
            im.paste(layer,(col*750,row*530+50));draw.text((col*750+15,row*530+10),name+' / '+label,font=font,fill='white')
    draw.text((15,1090),'Same corners over the true 4x reference and mapped AF patch. Blue: native. Orange: donor.',font=font,fill='white')
    draw.text((15,1125),'Red edges mark the six right-side flags; overlays include backfaces. Six matching flags occur on the left.',font=font,fill='white');im.save(OUT/'armpit-vanilla-comparison.png')

if __name__=='__main__':run()
