"""Build a request's fitting atlas from the actually selected native AF bodies."""
import json,subprocess
from pathlib import Path
import numpy as np
from clean_reference import normals
from refit_routing import digest


def prepare(config,legacy,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);root=Path(__file__).resolve().parent
    inputs={str(Path(p).resolve()):digest(p) for p in [config['bodyAtlas'],config['finalDensityReference'],*legacy['targets'].values(),*legacy.get('originals',{}).values()]}
    job=dict(library=legacy['library'],targets=legacy['targets'],legOptions=legacy.get('legOptions',[]),output=str((out/'native-bodies.json').resolve()))
    if 'originals' in legacy:job['originals']=legacy['originals']
    if 'dalamudDirectory' in legacy:job['dalamudDirectory']=legacy['dalamudDirectory']
    (out/'inspect.json').write_text(json.dumps(job,indent=2)+'\n')
    if legacy.get('nativeBodies'):
        import shutil
        shutil.copyfile(legacy['nativeBodies'],out/'native-bodies.json')
    else:subprocess.run(['dotnet',str(root/'tools/runtime-bridge/bin/Debug/net10.0-windows/Bridge.dll'),'--inspect-bodies',str((out/'inspect.json').resolve())],check=True)
    bodies=json.loads((out/'native-bodies.json').read_text());base=dict(np.load(config['finalDensityReference']));atlas=dict(np.load(config['bodyAtlas']))
    triangle=base['triangles'];desired=np.zeros((len(triangle),3,3));native_desired=desired.copy();per_corner=[];all_names=list(map(str,base['boneNames']))
    for region,slot in [('top','_top'),('legs','_dwn')]:
        data=bodies[slot];indices=np.asarray(data['indices'],int).reshape(-1,3);selected=base['group']==region
        if len(indices)!=selected.sum():raise ValueError('Selected AF body topology is incompatible with the atlas')
        count=int(indices.max())+1;p=np.zeros((count,3));uv=np.zeros((count,2));weights=[{} for _ in range(count)]
        for row in data['vertices']:
            i=row['vertex'];p[i]=np.asarray(row['position'])*1000;uv[i]=row['uv'];weights[i]=row['weights']
            for n in weights[i]:
                if n not in all_names:all_names.append(n)
        np.testing.assert_allclose(uv[indices],base['uv'][selected],rtol=0,atol=1e-7)
        cleanup=(base['position']-base['sourcePosition'])[triangle[selected]]
        native_desired[selected]=p[indices]
        desired[selected]=p[indices]+cleanup
        per_corner.append((selected,indices,weights))
    position=np.zeros_like(base['position']);counts=np.zeros(len(position),int)
    np.add.at(position,triangle.ravel(),desired.reshape(-1,3));np.add.at(counts,triangle.ravel(),1);position/=counts[:,None]
    error=float(np.linalg.norm(position[triangle]-desired,axis=2).max())
    if error>1e-4:raise ValueError('Selected body splits aliases in the fitting atlas; use existing solver')
    packed=np.zeros((len(triangle),3,len(all_names)))
    for selected,indices,weights in per_corner:
        w=np.zeros((len(weights),len(all_names)))
        for i,row in enumerate(weights):
            for name,value in row.items():w[i,all_names.index(name)]=value/255
        packed[selected]=w[indices]
    np.testing.assert_allclose(packed.sum(2),1,atol=1e-12)
    target={**base,'position':position,'normal':normals(position,triangle)[triangle],'weights':packed,'boneNames':np.asarray(all_names)}
    modified={**atlas,'targetPosition':target['position'],'targetNormal':target['normal']}
    native_position=np.zeros_like(position)
    np.add.at(native_position,triangle.ravel(),native_desired.reshape(-1,3));native_position/=counts[:,None]
    modified['nativeTargetPosition']=native_position
    modified['nativeTargetNormal']=normals(native_position,triangle)[triangle]
    if bodies.get('contactExtras'):
        extra = np.asarray(bodies['contactExtras'], dtype=float)
        if extra.ndim != 3 or extra.shape[1:] != (3, 3) or not np.isfinite(extra).all():
            raise ValueError('Invalid hand or foot contact geometry')
        modified['contactExtras'] = extra
    if bodies.get('sourceInterfaces'):
        modified['sourceInterfaceEdges']=np.asarray(bodies['sourceInterfaces'],float)
    if bodies.get('sourceSkinSurface'):
        modified['sourceRestTriangles']=np.asarray([f['position'] for f in bodies['sourceSkinSurface']],float)
        modified['sourceRestNormals']=np.asarray([f['normal'] for f in bodies['sourceSkinSurface']],float)
    np.savez_compressed(out/'fitting-body.npz',**target);np.savez_compressed(out/'atlas.npz',**modified)
    for p,sha in inputs.items():
        if digest(p)!=sha:raise ValueError('Body input changed during preparation')
    (out/'report.json').write_text(json.dumps(dict(inputHashes=inputs,aliasMaximumMm=error,cleanupInheritedFromBase=True),indent=2)+'\n')
    return {**config,'bodyAtlas':str((out/'atlas.npz').resolve()),'finalDensityReference':str((out/'fitting-body.npz').resolve())}
