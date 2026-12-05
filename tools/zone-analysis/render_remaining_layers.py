"""Save matched final layer comparisons and a reproducible selection receipt."""
from review_acceptance_regions import *
import hashlib

def main():
    out=BASE/'remaining-layer-final-v1';out.mkdir(exist_ok=True)
    cases=['etoile','holy-rainbow','ruffled-dress','credendum','cotton-smalls'];records=[]
    page=['<!doctype html><meta charset="utf-8"><title>Remaining layer cases</title><style>body{background:#18202a;color:#eee;font:18px system-ui;margin:24px}img{max-width:100%;display:block}a{color:#79d5ec}</style><h1>Remaining clothing-layer cases</h1><p>Matched cameras; freshly calculated geometry normals; texture normals OFF. Existing fits preserved. These checks concern independent clothing-layer contacts, not deferred movement or other acceptance warnings.</p>']
    for case in cases:
        folder=BASE/('remaining-layer-cases-v5' if case=='cotton-smalls' else 'remaining-layer-cases-v4')/case
        audit=json.loads((folder/'audit.json').read_text());r=json.loads((folder/'result.json').read_text())
        before=dict(np.load(r['beforeMesh']));after=dict(np.load(folder/'retained/mesh.npz'));a,q=before['position'],after['position'];t=before['triangles'];prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';report=json.loads((prep/'zones.json').read_text());fz=np.load(prep/'constraint-graph.npz')['faceZone']
        skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in fz]);colors=np.where(skin[:,None],[[96,169,189]],[[219,181,101]])
        delta=np.linalg.norm(q-a,axis=1);v=np.clip(delta[t].mean(1)/max(float(delta.max()),1e-12),0,1);heat=np.c_[65+190*v,110-55*v,185-135*v]
        def render(name,views,crop=None,rotation=None):
            aa,qq=a,q
            if rotation is not None:aa=a@rotation.T;qq=q@rotation.T
            ns=[normals(aa,t)[t],normals(qq,t)[t]];w,h=420,390
            sheet=Image.new('RGB',(w*3,(h+36)*len(views)+65),'#18202a');d=ImageDraw.Draw(sheet)
            for row,view in enumerate(views):
                axes=[2,1] if view=='side' else [0,2] if view=='under' else [0,1];ids=np.arange(len(a)) if crop is None else crop;target=np.r_[aa[ids],qq[ids]];lo=target[:,axes].min(0);hi=target[:,axes].max(0);pad=10;bounds=(lo[0]-pad,hi[0]+pad,lo[1]-pad,hi[1]+pad)
                if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
                for col,(p,c,n) in enumerate([(aa,colors,ns[0]),(qq,colors,ns[1]),(qq,heat,ns[1])]):
                    im,_,_=raster(p[t],view,bounds,(w,h),vertex_normals=n,face_colors=c);sheet.paste(im,(col*w,row*(h+36)+33));d.text((col*w+8,row*(h+36)+6),case+' / '+view+' / '+['Before','After','Movement'][col],font=FONT,fill='white')
            y=(h+36)*len(views);d.text((12,y+4),f'Independent contacts {audit["independentBefore"]} -> {audit["independentAfter"]}. Maximum movement {delta.max():.3f} mm.',font=FONT,fill='white');d.text((12,y+31),'Skin and trusted UV anchors fixed. Heatmap blue = zero; orange = case maximum.',font=SMALL,fill='white');sheet.save(out/name)
        render(case+'.png',['front','back','side'])
        page.append(f'<h2>{case}</h2><img src="{case}.png">')
        if case=='cotton-smalls':
            render('cotton-side-detail.png',['front','back','side'],np.unique(t[fz==22]),np.diag([-1.,1.,-1.]))
            page.append('<p>The largest correction is localized to the folded carrier-relative side detail. Two pre-existing inverted faces return to the verified carrier-facing direction and recover source area. The 16.745 mm maximum is not a global body adjustment.</p><img src="cotton-side-detail.png">')
        record=dict(audit);record['selectedMesh']=str((folder/'retained/mesh.npz').resolve());record['selectedObj']=str((folder/'retained/garment.obj').resolve());record['meshSha256']=hashlib.sha256((folder/'retained/mesh.npz').read_bytes()).hexdigest();records.append(record)
    code=['zone_layer_crossings.py','zone_skin_clearance.py','zone_clothing_clearance.py','zone_orientation.py','zone_native_shells.py'];hashes={x:hashlib.sha256((Path(__file__).parent/x).read_bytes()).hexdigest() for x in code}
    dump(out/'receipt.json',dict(cases=records,sourceCodeSha256=hashes,existingFitsOverwritten=False,pluginPublished=False,scope='Independent clothing-layer contacts; deferred movement and separate acceptance warnings remain outside this stage.'))
    (out/'index.html').write_text('\n'.join(page),encoding='utf-8');print(out,flush=True)

if __name__=='__main__':main()
