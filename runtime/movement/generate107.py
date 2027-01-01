from pathlib import Path
import sys,json,numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import regional,stomach
home,key,config,out=sys.argv[1:5]
home=Path(home)
sys.path.insert(0,str(home))
import generate,resolve
request=json.loads(Path(config).read_text(encoding='utf-8-sig'))
out=Path(out)
# Cold body and motion share a single interpreter. Cached bodies can
# still regenerate just the regional physics without rebuilding geometry.
if len(sys.argv) in (5,7):
    # Keep the surface UV while restoring the independent native decal atlas.
    original_reference=generate.target_reference
    def reference(root,layout,mesh,groups):
        original_reference(root,layout,mesh,groups)
        if layout!='female' or root.name=='hair':return
        from legacy_skin import skin_streams
        vertices=np.unique(mesh['triangles'][groups=='top'])
        for slot in ('_top','_dwn'):
            folder=root/slot
            attrs=np.fromfile(folder/'attributes.bin','u1').reshape(-1,24)
            positions=np.fromfile(folder/'positions.bin','u1').reshape(-1,28)
            t=np.fromfile(folder/'indices.bin','<u2').reshape(-1,3)
            back=mesh['uv'][vertices] if slot=='_top' else None
            t,positions,attrs=skin_streams(t,positions,attrs,back_uv=back)
            if slot=='_top':
                positions.tofile(folder/'positions.bin')
                t.astype('<u2').tofile(folder/'indices.bin')
            attrs.tofile(folder/'attributes.bin')
    generate.target_reference=reference
    generate.generate(key,request,out)
    if key=='female':
        mode=request['weightMode']
        meshes={}
        genital={'iv_kuritto','iv_inshin_l','iv_inshin_r','iv_omanko','iv_koumon','iv_koumon_l','iv_koumon_r'}
        for name in ('body','fitting'):
            path=out/(name+'.npz')
            with np.load(path) as data:
                mesh=dict(data)
            # Preserve AF thigh/support weights. The genital contribution follows
            # the hip, matching the attachment behaviour of both body references.
            ids=[i for i,bone in enumerate(mesh['bones']) if str(bone) in genital]
            hip=list(mesh['bones']).index('j_kosi')
            weights=mesh['weights'].copy()
            weights[:,hip]+=weights[:,ids].sum(axis=1)
            weights[:,ids]=0
            mesh['weights']=weights
            meshes[name]=stomach.apply(mesh,mode) if mode!='Off' else mesh
            np.savez_compressed(path,**meshes[name])
        generate.write(out/'stomach-mode.json',dict(mode=mode))
        resolve.atlas_pair(meshes,out)
        generate.target_reference(out,key,meshes['body'],np.load(out/'fitting-body.npz')['group'])
        # The managed hair material has its own UVs. Follow the same skin vertices
        # with their exact packed weights, retaining the original 0.1 mm lift.
        with np.load(out/'body.npz') as data, np.load(HERE/'hair.npz') as layer:
            i=layer['ids']
            m={k:data[k][i] for k in ('positions','normals','weights')}
            m.update(triangles=layer['triangles'],uv=layer['uv'],bones=data['bones'])
            m['positions']=m['positions']+.1*m['normals']
            groups=np.full(len(m['triangles'])+1,'legs')
            groups[-1]='top'
            m['triangles']=np.vstack((m['triangles'],m['triangles'][:1]))
            generate.target_reference(out/'hair',key,m,groups)
    from leg_boundaries import bare
    bare(out/'_dwn',key)
    bare(out/'_top',key,arms=True)
if len(sys.argv)>5:
    if len(sys.argv)==7:
        folder=out
        request=json.loads(Path(sys.argv[5]).read_text(encoding='utf-8-sig'))
        out=Path(sys.argv[6])
    else:
        folder=Path(sys.argv[5])
    selection=regional.read(folder/'selection.json')
    met=regional.measure(folder)
    out.mkdir()
    routes={}
    for game in regional.sources(key,selection,request):
        race=game.split('/')[2]
        _,data,audit=regional.compose(key,selection,met,request,race)
        (out/(race+'.phyb')).write_bytes(data)
        routes[game]=race+'.phyb'
    generate.write(out/'routes.json',routes)
