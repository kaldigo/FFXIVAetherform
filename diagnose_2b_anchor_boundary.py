"""Read-only UV lookup, provenance and interpolation audit of original 2B."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_binding import lookup,skin_uv
from garment_geometry import operator
from garment_analysis import digest
from reference_surface import patches,evaluate
from clean_reference import normals
from compare_af_bases import point_triangle,closest_surface
from diagnose_2b_initial_transfer import split_transfer,geometric_face_normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for


def replay_uv(mesh,analysis,binding,atlas,convention):
    t=mesh['triangles'];faces=np.asarray(analysis['skinFace'],int);vertex=t[faces].ravel()
    uv=skin_uv(mesh['sourceUv'],mesh['sourcePosition'],convention)
    query=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'][faces],uv[mesh['sourceFace'][faces]]).reshape(-1,2)
    region=atlas['sourceRegion'][binding['sourceFace'][vertex]]
    sf=np.full(len(vertex),-1,int);bf=sf.copy();sb=np.zeros((len(vertex),3));bb=sb.copy();ambiguous=np.zeros(len(vertex),bool)
    for label in np.unique(region):
        ids=np.flatnonzero(region==label);unique,inverse=np.unique(query[ids],axis=0,return_inverse=True)
        fs=np.flatnonzero((atlas['sourceRegion']==label)&atlas['sourceUvValid']);ft=np.flatnonzero(atlas['bodyRegion']==label)
        f,b,a=lookup(atlas['sourceUv'][fs],unique,atlas['sourcePosition'][atlas['sourceTriangles'][fs]])
        g,c,d=lookup(atlas['alignedUv'][ft],unique,atlas['mappedPosition'][atlas['bodyTriangles'][ft]])
        found=f[inverse]>=0;sf[ids[found]]=fs[f[inverse[found]]];sb[ids]=b[inverse]
        found=g[inverse]>=0;bf[ids[found]]=ft[g[inverse[found]]];bb[ids]=c[inverse]
        bad=np.zeros(len(unique),bool);bad[np.asarray(a+d,int)]=True;ambiguous[ids]=bad[inverse]
    known=(sf>=0)&(bf>=0);controls,_=patches(atlas['targetPosition'][atlas['bodyTriangles']],atlas['targetNormal'],atlas['bodyTriangles'])
    sa=np.full((len(vertex),3),np.nan);ta=sa.copy()
    sa[known]=np.einsum('ni,nij->nj',sb[known],atlas['sourcePosition'][atlas['sourceTriangles'][sf[known]]])
    ta[known]=evaluate(controls,bf[known],bb[known]);fixed=np.zeros(len(mesh['position']),bool);conflict=[]
    for i in np.unique(vertex[known]):
        hits=np.flatnonzero((vertex==i)&known)
        if max(np.linalg.norm(sa[hits]-sa[hits[0]],axis=1).max(),np.linalg.norm(ta[hits]-ta[hits[0]],axis=1).max())>1e-3:conflict.append(int(i))
        else:fixed[i]=True
    return dict(cornerVertex=vertex,query=query,sourceFace=sf,sourceBary=sb,bodyFace=bf,bodyBary=bb,ambiguous=ambiguous,replayedUvBackedVertex=fixed),conflict


def blend_row(position,triangles,binding,vertex,radius=18.):
    L,mass=operator(position,triangles);row=L.getrow(vertex);ids=row.indices[row.indices!=vertex];weights=-row[:,ids].toarray()[0]
    raw=binding['targetAnchor']-binding['sourceAnchor'];effective=binding['effectiveTargetAnchor']-binding['sourceAnchor']
    denominator=float(mass[vertex]+radius**2*L[vertex,vertex]);fraction=float(mass[vertex]/denominator)
    predicted=(mass[vertex]*raw[vertex]+radius**2*np.sum(weights[:,None]*effective[ids],axis=0))/denominator
    return dict(vertex=int(vertex),sourceDataWeightFraction=fraction,neighbourWeightFraction=1-fraction,neighbours=ids.tolist(),
                neighbourUvBacked=binding['uvBackedVertex'][ids].tolist(),neighbourCotangentWeight=weights.tolist(),
                rawDisplacement=raw[vertex].tolist(),effectiveDisplacement=effective[vertex].tolist(),predictedRowDisplacement=predicted.tolist(),
                equationResidualMm=float(np.linalg.norm(predicted-effective[vertex])),
                note='Screened positional displacement interpolation with Dirichlet UV values. This row does not constrain cross-boundary displacement derivatives or final-surface curvature.')


def uv_figure(folder,atlas,vertex_records):
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    query=np.array([v['queryUv'] for v in vertex_records.values()]);lo=query.min(0)-.006;hi=query.max(0)+.006
    image=Image.new('RGB',(1300,760),'#18202a');draw=ImageDraw.Draw(image)
    for panel,(key,title) in enumerate([('sourceUv','Source native UV coverage'),('alignedUv','Wrapped AF aligned-UV coverage')]):
        origin=panel*650;left=origin+55;top=75;size=540
        def screen(q):return [(left+float((v[0]-lo[0])/(hi[0]-lo[0]))*size,top+float((hi[1]-v[1])/(hi[1]-lo[1]))*size) for v in q]
        draw.text((origin+25,20),title,font=font,fill='white');draw.rectangle((left,top,left+size,top+size),fill='#24313d')
        allowed=(atlas['sourceRegion']=='legs')&atlas['sourceUvValid'] if key=='sourceUv' else atlas['bodyRegion']=='legs'
        uv=atlas[key];keep=allowed&np.all(uv.max(1)>=lo,axis=1)&np.all(uv.min(1)<=hi,axis=1)
        # Draw to a clipped panel so triangles beyond the zoom cannot cover labels.
        layer=Image.new('RGB',(size,size),'#24313d');ld=ImageDraw.Draw(layer)
        for tri in uv[keep]:
            points=[(x-left,y-top) for x,y in screen(tri)];ld.polygon(points,fill='#719db2',outline='#426273')
        image.paste(layer,(left,top))
        for vertex,record in vertex_records.items():
            x,y=screen([record['queryUv']])[0];color='#ff5d6e' if int(vertex)==1441 else '#fff2a8'
            draw.ellipse((x-6,y-6,x+6,y+6),fill=color,outline='#101820');draw.text((x+9,y-15),str(vertex),font=small,fill='white',stroke_width=2,stroke_fill='#18202a')
        if key=='sourceUv':
            rec=vertex_records['1441'];x,y=screen([rec['queryUv']])[0];xx,yy=screen([rec['nearestSourceUv']['point']])[0];draw.line((x,y,xx,yy),fill='#ff5d6e',width=3)
        draw.text((left,top+size+10),f'U: {lo[0]:.4f} to {hi[0]:.4f}    V: {lo[1]:.4f} to {hi[1]:.4f}',font=small,fill='white')
    draw.text((25,670),'Red 1441: missing native source UV, present on wrapped chart. Yellow: neighbouring UV-backed vertices.',font=font,fill='white')
    draw.text((25,706),'The source gap is 5.45 texels at 2048 resolution; the wrapped hit includes an estimated corner.',font=font,fill='white');image.save(folder/'uv-coverage.png')


def boundary_figure(folder,s,analysis,binding,initial):
    p=s['position'];t=s['triangles'];c=p[t].mean(1);roi=(abs(c[:,0])<100)&(c[:,1]>805)&(c[:,1]<925)&(c[:,2]<-10)
    skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True;status=binding['uvBackedVertex'][t].sum(1)
    colors=np.full((len(t),3),[170,170,170]);colors[skin&(status==3)]=[95,160,220];colors[skin&(status==0)]=[225,157,69];colors[skin&(status>0)&(status<3)]=[181,115,210]
    points=np.r_[p[np.unique(t[roi])],initial[np.unique(t[roi])]];image=Image.new('RGB',(1100,650),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    bounds=bounds_for(points,'back');bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
    for col,(title,v) in enumerate([('Source reconstruction',p),('Saved initial transfer',initial)]):
        layer,_,_=raster(v[t[roi]],'back',bounds,(550,480),vertex_normals=normals(v,t)[t[roi]],face_colors=colors[roi],tight_bounds=True)
        image.paste(layer,(col*550,45));draw.text((col*550+15,12),title,font=font,fill='white')
    draw.text((20,550),'Blue: UV-backed. Orange: geometric fallback. Purple: mixed triangles. Grey: clothing.',font=font,fill='white')
    draw.text((20,586),'Same original geometry and saved initial transfer; coverage colours only. No mesh changes.',font=font,fill='white');image.save(folder/'boundary-coverage.png')


def run(output):
    folder=Path(output)
    if folder.exists():raise ValueError('Use a new diagnostic folder')
    folder.mkdir();base=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn');root=base/'run'
    paths=[root/'reconstruction/normal-map-reference.npz',root/'bindings/bindings.npz',root/'analysis.json',root/'deformation/mesh.npz',Path('outputs/generic-body-atlas-v1/atlas.npz'),Path('outputs/fixed-corner-wrap-v1/mapping.npz'),base/'config.json']
    hashes={str(p):digest(p) for p in paths};s=np.load(paths[0]);b=np.load(paths[1]);analysis=json.loads(paths[2].read_text());atlas=np.load(paths[4]);mapping=np.load(paths[5]);cfg=json.loads(paths[6].read_text());p=s['position'];t=s['triangles']
    replay,conflict=replay_uv(s,analysis,b,atlas,cfg['skinUvConvention']);assert np.array_equal(replay['replayedUvBackedVertex'],b['uvBackedVertex'])
    np.savez_compressed(folder/'lookup-replay.npz',**replay);counts={};vertex_records={};marked=np.unique(t[[1713,1927]])
    controls,_=patches(atlas['targetPosition'][atlas['bodyTriangles']],atlas['targetNormal'],atlas['bodyTriangles'])
    for vertex in np.unique(replay['cornerVertex']):
        ix=np.flatnonzero(replay['cornerVertex']==vertex);sf=replay['sourceFace'][ix];bf=replay['bodyFace'][ix]
        if b['uvBackedVertex'][vertex]:reason='uvBacked'
        elif int(vertex) in conflict:reason='conflictingUvCorners'
        elif replay['ambiguous'][ix].any():reason='ambiguousUv'
        elif np.all(sf<0)&np.all(bf>=0):reason='sourceUvMissing_wrappedUvPresent'
        elif np.all(sf>=0)&np.all(bf<0):reason='wrappedUvMissing_sourceUvPresent'
        elif np.all(sf<0)&np.all(bf<0):reason='bothUvMissing'
        else:reason='mixedMissingCorners'
        counts[reason]=counts.get(reason,0)+1
        if vertex not in marked:continue
        k=ix[0];query=replay['query'][k];g=int(replay['bodyFace'][k]);c=replay['bodyBary'][k];source_mapped=c@atlas['mappedPosition'][atlas['bodyTriangles'][g]];target=evaluate(controls,np.array([g]),c[None])[0]
        fs=np.flatnonzero((atlas['sourceRegion']=='legs')&atlas['sourceUvValid']);uvtri=np.dstack([atlas['sourceUv'][fs],np.zeros((len(fs),3))]);distance,bary=point_triangle(np.r_[query,0.],uvtri);j=int(distance.argmin());uvclosest=bary[j]@atlas['sourceUv'][fs[j]]
        body_ids=atlas['bodyTriangles'][g]
        vertex_records[str(vertex)]=dict(reason=reason,queryUv=query.tolist(),sourceMatches=int((sf>=0).sum()),wrappedMatches=int((bf>=0).sum()),cornerSamples=len(ix),ambiguous=bool(replay['ambiguous'][ix].any()),
            savedBodyFace=int(b['bodyFace'][vertex]),uvBodyFace=g,savedSourceAnchor=b['sourceAnchor'][vertex].tolist(),wrappedUvSourcePoint=source_mapped.tolist(),
            sourceFootDifferenceMm=float(np.linalg.norm(source_mapped-b['sourceAnchor'][vertex])),rawTargetDifferenceMm=float(np.linalg.norm(target-b['targetAnchor'][vertex])),
            uvPairDisplacement=(target-source_mapped).tolist(),effectiveDisplacement=(b['effectiveTargetAnchor'][vertex]-b['sourceAnchor'][vertex]).tolist(),
            nearestSourceUv=dict(distance=float(distance[j]),texelsAt2048=float(distance[j]*2048),point=uvclosest.tolist(),face=int(fs[j])),
            wrappedTriangleProvenance=dict(vertices=body_ids.tolist(),native=mapping['lockedNativeCornerVertex'][body_ids].tolist(),donorGuided=mapping['donorGuidedVertex'][body_ids].tolist(),freeWrapped=mapping['wrappedFreeVertex'][body_ids].tolist(),donorCornerOwner=mapping['donorCornerOwner'][g].tolist()))
    row=blend_row(p,t,b,1441);variant,_=split_transfer(p,b);initial=variant['combined'];probe=initial.copy();probe[1441]+=np.array(vertex_records['1441']['uvPairDisplacement'])-np.array(vertex_records['1441']['effectiveDisplacement'])
    def turn(v):
        n=geometric_face_normals(v,t);return float(np.degrees(np.arccos(np.clip(n[1713]@n[1927],-1,1))))
    incident=np.flatnonzero(np.any(t==1441,axis=1));skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True
    report=dict(inputHashes=hashes,lookupReplayMatchesSavedPins=True,replayedConflicts=conflict,vertexReasonCounts=counts,markedVertices=vertex_records,interpolationRow=row,
                markedVertexAllIncidentFacesSkin=bool(skin[incident].all()),
                isolatedUvDisplacementProbe=dict(scope='Change only vertex 1441 displacement in memory; retain all other positions and the original offset rotation. Diagnostic only, no candidate exported.',beforeTurnDegrees=turn(initial),afterTurnDegrees=turn(probe)),
                findings='Native source-UV coverage gap changes correspondence path to geometric fallback. Displacement smoothing enforces neighbouring values but not cross-boundary derivatives, and leaves fallback source/body addresses and rotation in place. The apparent wrapped-UV match crosses native, donor and estimated corners, so it is not wholly native evidence. Simple single-point UV substitution worsens the kink. A coherent confidence-aware correspondence transition is needed before attempting a fix; this audit does not prove a complete replacement solver.',
                existingMeshesUnchanged=True,productionCodeChanged=False)
    code=folder/'code';code.mkdir()
    for name in ['diagnose_2b_anchor_boundary.py','garment_binding.py','garment_geometry.py','prepare_body_atlas.py','diagnose_2b_initial_transfer.py']:shutil.copy2(name,code/name)
    report['codeHashes']={p.name:digest(p) for p in code.iterdir()}
    uv_figure(folder,atlas,vertex_records);boundary_figure(folder,s,analysis,b,initial)
    assert all(digest(p)==sha for p,sha in hashes.items());(folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (folder/'index.html').write_text('<meta charset="utf-8"><title>2B UV anchor boundary diagnosis</title><style>body{background:#18202a;color:white;font:18px system-ui}img{max-width:100%}</style><h1>2B mixed-anchor boundary</h1><p>Read-only native UV coverage, wrapped-chart provenance and screened interpolation audit. No working mesh or solver changed.</p><a href="report.json">Measurements and provenance</a><img src="uv-coverage.png"><img src="boundary-coverage.png">',encoding='utf-8')
    print(json.dumps(dict(counts=counts,markedVertex=vertex_records['1441'],row=row,probe=report['isolatedUvDisplacementProbe']),indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
