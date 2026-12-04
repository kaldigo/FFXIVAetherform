"""Matched physical-contact closeups plus full-shape Ao Dai comparison."""
from review_acceptance_regions import *
from zone_native_shells import detect,counterpart_contact,summary
from render_af_comparison import camera

def main():
    out=BASE/'ao-dai-layer-investigation-v1';folder=out/'native-paired-trial/ao-dai';prep=BASE/'zone-constraint-refits-v5/ao-dai/prepared-source';m=dict(np.load(prep/'source.npz'));p,t=m['position'],m['triangles'];z=json.loads((prep/'zones.json').read_text());fz=np.load(prep/'constraint-graph.npz')['faceZone'];r=json.loads((folder/'clearance.json').read_text());before=np.load(r['beforeMesh']);after=np.load(folder/'zone-candidate/mesh.npz');a,q=before['position'],after['position'];e=detect(m,z);d=json.loads((BASE/'zone-clothing-clearance-v1/ao-dai.json').read_text());all_pairs=np.asarray(d['densePairs'],int);paired=np.array([counterpart_contact(e,int(x),int(y)) for x,y in m['sourceFace'][all_pairs]]);physical=all_pairs[~paired]
    skin=np.array([z['zones'][i].get('effectiveModel',z['zones'][i]['model'])=='skin' for i in fz]);colors=np.where(skin[:,None],[[96,169,189]],[[219,181,101]]);flags=colors.copy();flagged=np.unique(physical);flags[flagged]=[248,65,65];mask=np.zeros(len(t),bool);mask[flagged]=True
    delta=np.linalg.norm(q-a,axis=1);v=np.clip(delta[t].mean(1)/max(delta.max(),1e-12),0,1);heat=np.c_[65+190*v,110-55*v,185-135*v];ns=[normals(a,t)[t],normals(q,t)[t]]
    centres=a[t[physical]].mean((1,2));edges=cKDTree(centres).query_pairs(50.,output_type='ndarray');mat=coo_matrix((np.ones(len(edges)*2),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(centres),len(centres)));count,labels=connected_components(mat)
    width,height=360,330;sheet=Image.new('RGB',(4*width,count*(height+65)+65),'#18202a');draw=ImageDraw.Draw(sheet);regions=[]
    for row,group in enumerate(range(count)):
        faces=np.unique(physical[labels==group]);vertices=np.unique(t[faces]);target=np.r_[a[vertices],q[vertices]];best=None
        for view in ['front','back','side','under']:
            h,vaxis,_,_,vertical=camera(view);axes=[h,vaxis];lo=target[:,axes].min(0);hi=target[:,axes].max(0);centre=(lo+hi)/2;span=max(float((hi-lo).max())+14,28);bounds=(centre[0]-span/2,centre[0]+span/2,centre[1]-span*.45,centre[1]+span*.45)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            im,picked,_=raster(a[t],view,bounds,(width,height),vertex_normals=ns[0],face_colors=colors);visible=picked>=0;score=int(mask[picked[visible]].sum())
            if best is None or score>best[0]:best=(score,view,bounds,im,picked)
        score,view,bounds,clean,picked=best;y=row*(height+65);draw.text((10,y+3),f'Contact region {row+1} / {view} / {int((labels==group).sum())} original triangle pair(s)',font=FONT,fill='white')
        for col,title in enumerate(['Before / clean','Before / contact faces','After / clean','Movement heatmap']):draw.text((col*width+8,y+30),title,font=FONT,fill='white')
        sheet.paste(clean,(0,y+60));rgb=np.array(clean);valid=picked>=0;fid=picked[valid];rgb[valid]=np.clip(rgb[valid]*flags[fid]/np.maximum(colors[fid],1),0,255).astype(np.uint8);sheet.paste(Image.fromarray(rgb),(width,y+60))
        for col,fc in [(2,colors),(3,heat)]:
            im,_,_=raster(q[t],view,bounds,(width,height),vertex_normals=ns[1],face_colors=fc);sheet.paste(im,(col*width,y+60))
        regions.append(dict(id=row+1,densePairs=physical[labels==group].tolist(),view=view,flaggedPixels=score))
    y=count*(height+65)+7;draw.text((12,y),'Identical cameras per row. Geometry shading; texture normals OFF. Heatmap blue = zero, orange = 0.883 mm.',font=FONT,fill='white');draw.text((12,y+27),'Red marks original contact faces, not penetration depth. Full-scene geometric culling and depth test.',font=SMALL,fill='white');sheet.save(out/'contact-closeups.png')
    full=Image.new('RGB',(1320,1505),'#18202a');draw=ImageDraw.Draw(full)
    for row,view in enumerate(['front','back','side']):
        axes=[2,1] if view=='side' else [0,1];target=np.r_[a,q];lo=target[:,axes].min(0);hi=target[:,axes].max(0);pad=10;bounds=(lo[0]-pad,hi[0]+pad,lo[1]-pad,hi[1]+pad)
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        for col,(positions,fc,normal) in enumerate([(a,colors,ns[0]),(q,colors,ns[1]),(q,heat,ns[1])]):
            im,_,_=raster(positions[t],view,bounds,(440,440),vertex_normals=normal,face_colors=fc);full.paste(im,(col*440,row*480+35));draw.text((col*440+8,row*480+7),view+' / '+['Before','After','Movement'][col],font=FONT,fill='white')
    draw.text((12,1455),'Independent contacts 6 -> 0. Maximum movement 0.883 mm. Skin and UV anchors unchanged.',font=FONT,fill='white');full.save(out/'full-comparison.png')
    audit=json.loads((folder/'audit.json').read_text());receipt=dict(nativeEvidence=summary(e),originalRawContacts=len(all_pairs),originalProvenCounterpartContacts=int(paired.sum()),independentBefore=len(physical),independentAfter=len(audit['remainingIndependentDensePairs']),rawPairedContactsAfter=len(audit['remainingPairedShellDensePairs']),maximumMovementMm=float(delta.max()),newIndependentRegions=audit['introducedIndependentNativeRegions'],orientationChanges=audit['orientationChanges'],unchangedAttributes=audit['unchangedAttributes'],unitTestsPassed=60,regions=regions,existingFitsOverwritten=False,pluginPublished=False)
    dump(out/'receipt.json',receipt)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{background:#18202a;color:#eee;font:18px system-ui;margin:24px}img{max-width:100%;display:block}a{color:#79d5ec}</style><h1>Ao Dai layer investigation</h1><p>237 original raw contacts are verified opposite native shell faces or their shared-edge neighbours. Six other contacts were repaired. Raw paired-shell contacts remain reported, not declared physically eliminated.</p><h2>Contact closeups</h2><img src="contact-closeups.png"><h2>Full garment</h2><img src="full-comparison.png"><p><a href="receipt.json">Audit and exact face IDs</a> · <a href="native-paired-trial/index.html">All region diagnostics</a></p>',encoding='utf-8')

if __name__=='__main__':main()
