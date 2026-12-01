"""Bake the accepted body atlas for the existing NativeMorph binary consumer."""
import argparse,gzip,hashlib,json,struct
from pathlib import Path
import numpy as np
from compare_af_bases import load_af,compatible_occurrences


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def encode(rest,triangles,hosts,bary,residual,upper,lower,shared=False):
    if not np.isfinite(rest).all() or not np.isfinite(bary).all() or not np.isfinite(residual).all():raise ValueError('Nonfinite correspondence')
    if len(hosts)!=len(rest) or bary.shape!=(len(rest),3) or residual.shape!=bary.shape:raise ValueError('Inconsistent correspondence')
    if np.any(hosts<0) or np.any(hosts>=upper+lower) or not np.allclose(bary.sum(1),1,atol=1e-7) or bary.min()<-1e-7:raise ValueError('Invalid body addresses')
    if shared:
        head=struct.pack('<4s3i',b'AFS1',len(rest),upper,lower);geometry=b''
    else:
        head=struct.pack('<4s4i',b'AFW2',len(rest),len(triangles),upper,lower)
        geometry=np.asarray(rest,'<f8').tobytes()+np.asarray(triangles,'<i4').tobytes()
    payload=head+geometry+np.asarray(hosts,'<i4').tobytes()+np.asarray(bary,'<f4').tobytes()+np.asarray(residual,'<f4').tobytes()
    return gzip.compress(payload,mtime=0)


def bake(atlas_path,af_path,bodies,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);bodies=Path(bodies)
    paths=[Path(atlas_path),Path(af_path)]+[bodies/(f'af_top_{i:02}.json') for i in range(4)]+[bodies/f'af_dwn_{i:02}.json' for i in (4,1)]
    hashes={str(p.resolve()):digest(p) for p in paths};atlas=np.load(atlas_path);af=np.load(af_path)
    np.testing.assert_array_equal(atlas['bodyTriangles'],af['triangles']);np.testing.assert_array_equal(atlas['targetPosition'],af['position'])
    # The accepted AF-in-vanilla mesh ALREADY has exact corner correspondence
    # with AF. Keep that pair directly. Inverting it by nearest projection of
    # the denser vanilla mesh introduces unnecessary error in curved areas.
    rest=atlas['mappedPosition'];triangles=atlas['bodyTriangles'];bt=triangles
    vertices,first=np.unique(bt.ravel(),return_index=True)
    np.testing.assert_array_equal(vertices,np.arange(len(rest)))
    hosts=first//3;bary=np.eye(3)[first%3]
    np.testing.assert_array_equal(rest[bt[hosts]][np.arange(len(rest)),first%3],rest)
    tops=[load_af(bodies/f'af_top_{i:02}.json') for i in range(4)]
    legs={i:load_af(bodies/f'af_dwn_{i:02}.json') for i in (4,1)}
    if not all(compatible_occurrences(tops[1],p) for p in tops) or not compatible_occurrences(legs[4],legs[1]):raise ValueError('AF preset occurrence topology differs')
    upper=len(tops[1]['position']);lower=len(legs[4]['position'])
    np.testing.assert_array_equal(af['group'],np.array(['top']*upper+['legs']*lower))
    native=np.concatenate([tops[1]['position'],legs[4]['position']])
    np.testing.assert_allclose(af['uv'],np.concatenate([tops[1]['uv'],legs[4]['uv']]),atol=1e-7)
    desired=np.einsum('ni,nij->nj',bary,af['position'][bt[hosts]])
    native_sample=np.einsum('ni,nij->nj',bary,native[hosts]);residual=(desired-native_sample)/1000
    # Round-trip the exact types used by the existing C# BinaryReader.
    w=bary.astype('<f4');r=residual.astype('<f4');replayed=np.einsum('ni,nij->nj',w,native[hosts])+1000*r
    error=np.linalg.norm(replayed-desired,axis=1)
    if error.max()>.001:raise ValueError('Runtime binary precision exceeds 0.001 mm')
    (out/'NativeMorph.map.gz').write_bytes(encode(rest,triangles,hosts,bary,residual,upper,lower))
    sizes=out/'WrapSizes';sizes.mkdir()
    for chest in ['XS','Small','Medium','Large']:
        for leg in ['Medium','Large']:
            if (chest,leg)==('Small','Medium'):continue
            (sizes/(chest+'-'+leg+'.gz')).write_bytes(encode(rest,triangles,hosts,bary,residual,upper,lower,True))
    # The old skin/cut mapper has a separate AFM1 resource. Keep its source
    # surface in agreement with NativeMorph rather than leaving the old wrap.
    skin_map=bytearray(b'AFM1')
    for region in ('top','legs'):
        take=af['group']==region;positions=np.asarray(rest[triangles[take]]/1000,'<f4');uv=np.asarray(af['uv'][take],'<f4')
        skin_map.extend(struct.pack('<i',positions.shape[0]*3));skin_map.extend(hashlib.sha256(uv.tobytes()).digest());skin_map.extend(positions.tobytes())
    (out/'VanillaAF.map.gz').write_bytes(gzip.compress(skin_map,mtime=0))
    np.savez_compressed(out/'binding.npz',sourcePosition=rest,sourceTriangles=triangles,hostFace=hosts,hostBarycentric=bary,cleanupResidualModelUnits=residual,baseTargetPosition=desired)
    for path,sha in hashes.items():
        if digest(path)!=sha:raise ValueError('Body input changed during bake')
    report=dict(schema=1,format='AFW2 + AFS1 + AFM1',atlas=str(Path(atlas_path).resolve()),inputHashes=hashes,
                sourceVertices=len(rest),sourceTriangles=len(triangles),upperFaces=upper,lowerFaces=lower,
                sourceCornerReplayMaximumMm=0.,
                binaryReplayMaximumMm=float(error.max()),mappingMethod='Direct accepted AF-in-vanilla to AF corner correspondence; no inverse nearest projection. Shared AF occurrence addresses across size presets',
                cleanupPolicy='Accepted Small/Medium fitting-envelope displacement retained relative to native body; other presets carry that displacement through their common topology',
                oldSolverAlgorithmChanged=False,gameModelExportValidated=False,livePluginUpdated=False,
                outputs={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('inputHashes','outputs')},indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--atlas',default='outputs/generic-body-atlas-v1/atlas.npz');p.add_argument('--af',default='outputs/af-rear-cleft-v3/af-fitting-reference.npz');p.add_argument('--bodies',default='../.work/resolver-preparation-20261118/bodies');p.add_argument('--output',required=True);a=p.parse_args();bake(a.atlas,a.af,a.bodies,a.output)
