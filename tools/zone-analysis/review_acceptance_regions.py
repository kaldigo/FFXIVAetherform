"""Read-only localization of saved acceptance flags; never repairs a mesh."""
import sys,json,html
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'runtime/refit'))
from mesh_crossings import paired_intersections
from clean_reference import normals
from surface_diagnostics import raster
from zone_layers import layer_rows,hard_controls

BASE=ROOT.parent/'Aetherform Refit Tool/outputs'
INPUT=BASE/'zone-drape-layer-review-v2'
OUT=BASE/'zone-acceptance-review-v1'
FONT=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
SMALL=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',14)

def dump(path,data):
    path.write_text(json.dumps(data,indent=2),encoding='utf-8')

def crossings(p,initial,q,t,native,reported):
    records=[];allfaces=[]
    for a,b in reported:
        fa=np.flatnonzero(native==a);fb=np.flatnonzero(native==b)
        x=np.repeat(fa,len(fb));y=np.tile(fb,len(fa))
        keep=~np.any(t[x,:,None]==t[y,None,:],axis=(1,2));x,y=x[keep],y[keep]
        hit=paired_intersections(q[t[x]],q[t[y]])
        if not hit.any():continue
        u,v=x[hit],y[hit];allfaces.extend(np.r_[u,v].tolist())
        records.append(dict(nativeFaces=[int(a),int(b)],densePairs=np.c_[u,v].tolist(),
            initialDenseContacts=int(paired_intersections(initial[t[x]],initial[t[y]]).sum()),
            sourceDenseContacts=int(paired_intersections(p[t[x]],p[t[y]]).sum())))
    return records,np.unique(allfaces).astype(int)

def region_image(case,number,faces,states,t,colors,flag_colors,flag_mask,uv,folder,state_normals,state_labels=None,legend=None):
    # Three external views, with real geometric culling and full-scene depth.
    # Highlights mark flagged faces, not a claimed intersection depth or line.
    w,h=390,340;sheet=Image.new('RGB',(w*4,h*3+145),'#18202a');d=ImageDraw.Draw(sheet)
    visible={};labels=state_labels or ['Vanilla reconstruction','Initial AF transfer','Current / clean','Current / flagged faces']
    for row,view in enumerate(['front','back','side']):
        axes=[2,1] if view=='side' else [0,1]
        target=states[2][np.unique(t[faces])];span=np.ptp(target[:,axes],axis=0)
        extent=max(38.,float(span.max())+22.)
        for col,s in enumerate([0,1,2,2]):
            p=states[s];centre=p[np.unique(t[faces])].mean(0)
            cx,cy=centre[axes];bounds=(cx-extent/2,cx+extent/2,cy-extent*.44,cy+extent*.44)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            if col==3:
                rgb=np.array(tile);valid=picked>=0;fid=picked[valid]
                rgb[valid]=np.clip(rgb[valid]*flag_colors[fid]/np.maximum(colors[fid],1),0,255).astype(np.uint8)
                tile=Image.fromarray(rgb)
            else:
                tile,picked,bc=raster(p[t],view,bounds,(w,h),vertex_normals=state_normals[s][t],face_colors=colors)
            if col==3:
                shown=picked[picked>=0];visible[view]=dict(flaggedFacesVisible=int(np.intersect1d(shown,np.flatnonzero(flag_mask)).size),flaggedPixels=int(flag_mask[shown].sum()))
            sheet.paste(tile,(col*w,row*h+35));d.text((col*w+7,row*h+8),view+' / '+labels[col],font=SMALL,fill='white')
    notes=legend or ['Red: crossing faces; pink: orientation warning; cyan: UV conflict incident faces.','Orange: failed layer-witness incident vertices. Geometry shading; normal maps OFF to expose the surface.']
    y=h*3+42;d.text((12,y),f'{case} / region {number:02d} | '+notes[0],font=FONT,fill='white')
    d.text((12,y+27),notes[1],font=FONT,fill='white')
    d.text((12,y+54),'Opaque full-scene depth test. Hidden flags are NOT painted through the garment. Views centred on the same face IDs.',font=SMALL,fill='white')
    sheet.save(folder/f'region-{number:02d}.png');return visible

def main():
    OUT.mkdir(exist_ok=True);reviews=[]
    for folder in sorted(INPUT.iterdir()):
        case=folder.name;run=folder/'medium'
        if not (run/'result.json').exists():continue
        dest=OUT/case;dest.mkdir(exist_ok=True)
        if (dest/'diagnostics.json').exists():
            reviews.append(json.loads((dest/'diagnostics.json').read_text()));print(case,'using completed diagnostic renders',flush=True);continue
        prepared=BASE/'zone-constraint-refits-v5'/case/'prepared-source'
        source=np.load(prepared/'source.npz');graph=np.load(prepared/'constraint-graph.npz')
        report=json.loads((prepared/'zones.json').read_text());result=json.loads((run/'result.json').read_text())
        p=source['position'];t=source['triangles'];native=source['sourceFace'];q=np.load(run/'zone-candidate/mesh.npz')['position'];initial=np.load(run/'initial-body-field/mesh.npz')['position']
        skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in graph['faceZone']])
        colors=np.where(skin[:,None],[[96,169,189]],[[219,181,101]]);marked=colors.copy();mask=np.zeros(len(t),bool)
        cr,cf=crossings(p,initial,q,t,native,result['crossings'].get('novelNativeCrossingPairs',[]))
        cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
        reversal=np.flatnonzero((np.sum(cross(q)*cross(initial),axis=1)<=0)&(np.linalg.norm(cross(p),axis=1)>1e-9))
        uv=np.asarray(result['bodyBinding']['uvConflictVertices'],int);uf=np.flatnonzero(np.isin(t,uv).any(1))
        binding=np.load(run/'bindings.npz');cloth=np.load(run/'cloth-layer-witnesses.npz')
        data=layer_rows(p,t,q,graph['faceZone'],report,skin,cloth=cloth)
        lf=np.empty(0,int);layer=[]
        if data is not None:
            C,b,kinds=data;raw=C@initial.ravel();b=np.where(raw>1e-4,np.minimum(b,raw),b);gap=C@q.ravel()
            hard=hard_controls(t,graph['faceZone'],report,binding['uvBackedVertex']);authority=np.asarray(abs(C[:,np.repeat(~hard,3)]).sum(1)).ravel()
            compatible=(authority<1e-10)&(gap>1e-3)&(gap<b);b[compatible]=gap[compatible]
            deficits=b-gap;bad=np.flatnonzero(deficits>1e-3);vertices=[]
            for i in bad:
                row=C.getrow(i);ids=np.unique(row.indices//3);vertices.extend(ids.tolist())
                layer.append(dict(row=int(i),kind=kinds[i],signedWitnessDeficitMm=float(deficits[i]),vertices=ids.tolist(),centre=q[ids].mean(0).tolist(),allHard=bool(hard[ids].all())))
            lf=np.flatnonzero(np.isin(t,np.unique(vertices)).any(1))
        for f,color in [(lf,[246,153,58]),(uf,[65,229,241]),(reversal,[238,91,219]),(cf,[246,68,67])]:marked[f]=color;mask[f]=True
        flagged=np.flatnonzero(mask);regions=[]
        if len(flagged):
            points=q[t[flagged]].mean(1);pairs=cKDTree(points).query_pairs(42.,output_type='ndarray')
            adjacency=coo_matrix((np.ones(len(pairs)*2),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(len(flagged),len(flagged)))
            count,labels=connected_components(adjacency)
            groups=[flagged[labels==i] for i in range(count)];groups.sort(key=lambda f:-len(f))
            state_normals=[normals(v,t) for v in [p,initial,q]]
            for k,f in enumerate(groups,1):
                visible=region_image(case,k,f,[p,initial,q],t,colors,marked,mask,uv,dest,state_normals)
                ids=np.unique(t[f]);near=[r for r in layer if np.intersect1d(ids,r['vertices']).size]
                regions.append(dict(id=k,denseFaces=f.tolist(),nativeFaces=np.unique(native[f]).tolist(),centre=q[ids].mean(0).tolist(),crossingFaces=int(np.intersect1d(f,cf).size),orientationWarningFaces=int(np.intersect1d(f,reversal).size),uvConflictFaces=int(np.intersect1d(f,uf).size),layerWitnessFaces=int(np.intersect1d(f,lf).size),maximumSampledDeficitMm=max([r['signedWitnessDeficitMm'] for r in near],default=0),visibility=visible))
        # Low-resolution full context, for finding each local crop on the garment.
        sheet=Image.new('RGB',(1080,500),'#18202a');d=ImageDraw.Draw(sheet)
        for j,view in enumerate(['front','back','side']):
            axes=[2,1] if view=='side' else [0,1];lo=q[:,axes].min(0);hi=q[:,axes].max(0);pad=10;bounds=(lo[0]-pad,hi[0]+pad,lo[1]-pad,hi[1]+pad)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            im,_,_=raster(q[t],view,bounds,(360,455),vertex_normals=normals(q,t)[t],face_colors=marked);sheet.paste(im,(j*360,32));d.text((j*360+8,7),case+' / '+view,font=FONT,fill='white')
        sheet.save(dest/'overview.png')
        review=dict(case=case,declineReasons=result['declineReasons'],regions=regions,crossings=cr,orientationWarningFaces=reversal.tolist(),uvConflictVertices=uv.tolist(),layerWitnesses=layer,uncertainAreaFraction=result['uncertainAreaFraction'],notes=['Orientation warning is relative to initial body transfer; not proof of source-winding inversion.','Crossing tests include coplanar contact. Highlighted faces do not measure penetration depth.','Signed layer deficits use source-addressed host triangles; may overstate finite-surface penetration.','Uncertain-area threshold is provisional, not a geometric defect.','All saved fits unchanged; source and fitted geometry read only.'])
        dump(dest/'diagnostics.json',review);reviews.append(review);print(case,len(regions),'regions;',len(cr),'native crossing pairs;',len(layer),'layer witnesses',flush=True)
    dump(OUT/'review.json',reviews)
    page=['<!doctype html><meta charset="utf-8"><title>Acceptance problem areas</title><style>body{background:#18202a;color:#eee;font:17px Segoe UI;margin:24px}img{max-width:100%;display:block}a{color:#74d0ef}summary{cursor:pointer;padding:12px}p{max-width:1100px}</style><h1>Saved candidate acceptance flags</h1><p>Medium / medium. Read-only inspection of latest saved fits. No repairs. Red crossing faces; pink orientation warnings; cyan UV conflict faces; orange layer witness faces. Normal maps OFF for geometry inspection. Flags are not automatically visible defects. Each crop shows original reconstruction, initial transfer, current clean and current marked.</p>']
    for r in reviews:
        c=r['case'];page.append(f'<h2>{html.escape(c)}</h2><p>{html.escape(", ".join(r["declineReasons"]))} · uncertainty {r["uncertainAreaFraction"]:.1%}</p><img src="{c}/overview.png">')
        for z in r['regions']:
            n=z['id'];page.append(f'<details><summary>Region {n:02d}: {z["crossingFaces"]} crossing faces, {z["orientationWarningFaces"]} orientation warnings, {z["uvConflictFaces"]} UV incident faces; sampled deficit {z["maximumSampledDeficitMm"]:.3f} mm (not penetration depth)</summary><img loading="lazy" src="{c}/region-{n:02d}.png"></details>')
        page.append(f'<p><a href="{c}/diagnostics.json">Exact face IDs and diagnostics</a></p>')
    (OUT/'index.html').write_text('\n'.join(page),encoding='utf-8')

if __name__=='__main__':main()
