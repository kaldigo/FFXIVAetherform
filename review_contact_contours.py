"""Read-only normal-mapped contact closeups and source/target contour checks."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_analysis import digest
from garment_topology import weld_garment
from garment_contact_contours import edge_samples
from inspect_remaining_clips import basis
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from reconstruct_gear_normals import GearNormalField
from surface_diagnostics import raster

SCENES={
    'c0201e0038_top':('Holy Rainbow / rear opening',[277,347],[-.3,.1,-1],[-1,.05,-1],38.),
    'c0201e0773_top':('Hesychast / armhole',[1532,1569],[.6,-.2,-1],[1,-.4,-.2],38.),
    'c0201e0694_top':('Etoile / armhole',None,[.6,-.2,-1],[1,-.3,0],45.),
}

def run(root,previous,output):
    root=Path(root);previous=Path(previous);out=Path(output)
    if out.exists():raise ValueError('Use a new review directory')
    out.mkdir(parents=True);reports=[]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',16)
    for model,(title,edge,d1,d2,radius) in SCENES.items():
        folder=root/model;oldfolder=previous/model
        result=json.loads((folder/'result.json').read_text())
        if result['status']!='current-preview-complete':raise ValueError(model+' has no completed result')
        paths=[folder/'run/reconstruction/normal-map-reference.npz',Path(result['finalMesh']),oldfolder/'run/reconstruction/normal-map-reference.npz',Path(json.loads((oldfolder/'result.json').read_text())['finalMesh'])]
        hashes={str(p):digest(p) for p in paths}
        s=dict(np.load(paths[0]));old=dict(np.load(paths[2]));q=np.load(paths[1])['position'];oq=np.load(paths[3])['position']
        policy=json.loads(str(s['contactContourPolicy']));v,t=weld_garment(s)
        if edge is None:
            pair=min(policy['pairs'],key=lambda p:np.linalg.norm(v[p['skinEdge']].mean(0)-[130,1300,-30]))
        else:pair=next(p for p in policy['pairs'] if sorted(p['skinEdge'])==sorted(edge))
        si=np.array(pair['skinVertex']);ci=np.array(pair['clothVertex']);su=np.array(pair['skinParameter']);cu=np.array(pair['clothParameter'])
        osi,osu=edge_samples(old,t,pair['skinEdge'],pair['skinFace']);oci,ocu=edge_samples(old,t,pair['clothEdge'],pair['clothFace'])
        cfg=json.loads((folder/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field)
        analysis=json.loads((folder/'run/analysis.json').read_text());skin=np.zeros(len(s['triangles']),bool);skin[analysis['skinFace']]=True
        colors=np.where(skin[:,None],[111,173,195],[220,180,115])
        columns=[('Previous reconstruction',old,old['position']),('Contact reconstruction',s,s['position']),('Previous AF refit',old,oq),('Coupled AF refit',s,q)]
        image=Image.new('RGB',(1800,1030),'#18202a');draw=ImageDraw.Draw(image);draw.text((12,8),title+' / original normal maps ON',font=font,fill='white')
        samplers=[MaterialSampler(m,field,material_frames(p,m['triangles'],m,field,signs)[0]) for label,m,p in columns]
        for row,direction in enumerate([d1,d2]):
            B=basis(direction)
            sourcecenter=(s['position'][si].mean(0)+old['position'][osi].mean(0))/2
            targetcenter=(q[si].mean(0)+oq[osi].mean(0))/2
            for col,((label,m,p),sampler) in enumerate(zip(columns,samplers)):
                center=(sourcecenter if col<2 else targetcenter)@B
                bounds=(center[0]-radius,center[0]+radius,center[1]-radius*.8,center[1]+radius*.8)
                def sample(f,b,sampler=sampler,B=B):return sampler.sample(f,b)@B
                layer,_,_=raster(p[m['triangles']]@B,'front',bounds,(450,340),normal_sampler=sample,face_colors=colors,tight_bounds=True)
                image.paste(layer,(450*col,75+row*385));draw.text((450*col+8,45+row*385),label,font=small,fill='white')
        metrics=[]
        for label,m,p in columns:
            current=m is s;ss=si if current else np.array(osi);cc=ci if current else np.array(oci);us=su if current else np.array(osu);uc=cu if current else np.array(ocu)
            at=np.stack([np.interp(us,uc,p[cc,k]) for k in range(3)],axis=1)
            chord=(1-uc[:,None])*p[cc[0]]+uc[:,None]*p[cc[-1]]
            metrics.append(dict(phase=label,selectedPairGapMm=float(np.linalg.norm(p[ss]-at,axis=1).max()),clothChordBendMm=float(np.linalg.norm(p[cc]-chord,axis=1).max()),skinPoints=len(ss),clothPoints=len(cc)))
        attachment=np.load(folder/'run/refit/attachments.npz');refit=json.loads((folder/'run/refit/report.json').read_text())
        native=np.array(policy['nativeVertex']);masters=np.unique(np.concatenate([native[c['masterNative']] for c in policy['curves']]))
        final_master_error=float(np.linalg.norm(q[masters]-attachment['contactBeforePosition'][masters],axis=1).max())
        refit_q=np.load(folder/'run/refit/mesh.npz')['position'];fixed=attachment['contactFixedVertex']
        boundary_drift=float(np.linalg.norm(q[fixed]-refit_q[fixed],axis=1).max())
        unchanged=attachment['uvBackedVertex']&~attachment['contactAdjustedVertex']
        uv_drift=float(np.linalg.norm(q[unchanged]-attachment['initialBodyRotationPosition'][unchanged],axis=1).max())
        assert max(final_master_error,boundary_drift,uv_drift)<1e-8
        assert all(result['preservation']['payloadUnchanged'].values())
        assert result['preservation']['clothingUvUnchanged']
        assert result['preservation']['hardControlMaximumMovementMm']<1e-8
        gaps=[]
        for p in policy['pairs']:
            ss=np.array(p['skinVertex']);cc=np.array(p['clothVertex']);at=np.stack([np.interp(p['skinParameter'],p['clothParameter'],q[cc,k]) for k in range(3)],axis=1)
            gaps.append(float(np.linalg.norm(q[ss]-at,axis=1).max()))
        contours=refit['contactContours'];draw.text((12,865),'Skin and clothing are depth-tested with the entire outfit; no hidden faces exposed.',font=font,fill='white')
        draw.text((12,900),'Selected edge gap: previous %.3f mm; coupled %.4f mm. Entire paired boundary: max %.4f mm.'%(metrics[2]['selectedPairGapMm'],metrics[3]['selectedPairGapMm'],max(gaps,default=0)),font=font,fill='white')
        draw.text((12,935),'Native garment anchors retained. UV coordinates, topology and movement data retained; skin edge positions follow clothing.',font=small,fill='white')
        draw.text((12,969),'Source opening bend: previous %.3f mm; reconstructed %.3f mm (same native endpoints).'%(metrics[0]['clothChordBendMm'],metrics[1]['clothChordBendMm']),font=small,fill='white')
        image.save(out/(model+'-closeups.png'))
        report=dict(model=model,name=title,selectedPair=pair,phaseMetrics=metrics,maximumFinalBoundaryGapMm=max(gaps,default=0),contactTransition=contours,preservation=result['preservation'],finalPrimaryGarmentAnchorMovementMm=final_master_error,downstreamContactBoundaryDriftMm=boundary_drift,finalUnadjustedUvPositionErrorMm=uv_drift,unadjustedUvPositionErrorMm=refit['unadjustedUvPositionErrorMm'],inputHashes=hashes)
        assert hashes=={str(p):digest(p) for p in paths}
        (out/(model+'.json')).write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
        print(model,'gap',report['maximumFinalBoundaryGapMm'],flush=True)
    (out/'report.json').write_text(json.dumps(dict(cases=reports,previous=str(previous),current=str(root),scope='Three fresh general contour trials; unchanged-strength original normal maps; depth-tested closeups. Boundary gap is correspondence distance, not exhaustive collision certification.'),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',required=True);p.add_argument('--previous',default='outputs/ten-shared-join-rerun-v1');p.add_argument('--output',required=True);a=p.parse_args();run(a.batch,a.previous,a.output)
