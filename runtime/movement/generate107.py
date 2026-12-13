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
        from scipy.spatial import cKDTree
        with np.load(HERE/'legacy.npz') as source:
            # Use authored Bibo triangles so UV seams remain independent.
            tri=source['uv'][source['triangles']]
            delta=tri[:,1:]-tri[:,:1]
            inverse=np.linalg.pinv(delta)
            query=mesh['uv']%1
            _,ids=cKDTree(tri.mean(axis=1)).query(query,k=min(64,len(tri)))
            local=query[:,None]-tri[ids,0]
            pair=np.einsum('vki,vkij->vkj',local,inverse[ids])
            bary=np.concatenate([1-pair.sum(axis=2,keepdims=True),pair],axis=2)
            bary=np.maximum(bary,0);bary/=bary.sum(axis=2,keepdims=True)
            closest=np.einsum('vki,vkij->vkj',bary,tri[ids])
            error=np.linalg.norm(closest-query[:,None],axis=2)
            best=error.argmin(axis=1);rows=np.arange(len(query))
            addresses=ids[rows,best];weights=bary[rows,best]
            decal=np.einsum('vi,vij->vj',weights,source['decal'][source['triangles'][addresses]])
            decal[error[rows,best]>.002]=0
        for slot,region in [('_top','top'),('_dwn','legs')]:
            folder=root/slot
            vertices=np.unique(mesh['triangles'][groups==region])
            path=folder/'attributes.bin'
            attrs=np.fromfile(path,'u1').reshape(-1,24)
            attrs[:,20:24]=(decal[vertices] if region=='top' else np.zeros((len(vertices),2))).astype('<f2').view('u1')
            attrs.tofile(path)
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
