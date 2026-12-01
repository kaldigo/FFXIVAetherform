"""Bake the accepted body atlas for the existing NativeMorph binary consumer."""
import argparse,gzip,hashlib,json,struct
from pathlib import Path
import numpy as np
from compare_af_bases import closest_surface,load_af,compatible_occurrences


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


def bake(atlas_path,af_path,bodies,output,legacy_reference='../FFXIVAetherform/solver/NativeMorph.map.gz'):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);bodies=Path(bodies)
    paths=[Path(atlas_path),Path(af_path),Path(legacy_reference)]+[bodies/(f'af_top_{i:02}.json') for i in range(4)]+[bodies/f'af_dwn_{i:02}.json' for i in (4,1)]
    hashes={str(p.resolve()):digest(p) for p in paths};atlas=np.load(atlas_path);af=np.load(af_path)
    np.testing.assert_array_equal(atlas['bodyTriangles'],af['triangles']);np.testing.assert_array_equal(atlas['targetPosition'],af['position'])
    # The old solver owns a VANILLA-topology rest/AF-shaped pair. Read only its
    # rest positions, triangles and coarse top/leg addresses; discard its old
    # target positions and detailed correspondence. Resample the improved
    # displacement field onto that unchanged template.
    with gzip.open(legacy_reference,'rb') as f:
        magic,nv,nf,old_upper,old_lower=struct.unpack('<4s4i',f.read(20))
        if magic!=b'AFW2' or not 0<nv<1_000_000 or not 0<nf<2_000_000:raise ValueError('Invalid legacy vanilla template')
        rest=np.frombuffer(f.read(nv*24),'<f8').reshape(nv,3).copy()
        triangles=np.frombuffer(f.read(nf*12),'<i4').reshape(nf,3).copy()
        old_hosts=np.frombuffer(f.read(nv*4),'<i4').copy()
    if triangles.min()<0 or triangles.max()>=nv:raise ValueError('Invalid vanilla template indices')
    bt=atlas['bodyTriangles'];hosts=np.full(nv,-1,int);bary=np.zeros_like(rest);distance=np.zeros(nv)
    source_anchor=np.zeros_like(rest)
    for region,selection in [('top',old_hosts<old_upper),('legs',old_hosts>=old_upper)]:
        ids=np.flatnonzero(selection);faces=np.flatnonzero(atlas['bodyRegion']==region)
        d,hit,bc=closest_surface(rest[ids],atlas['mappedPosition'][bt[faces]])
        hosts[ids]=faces[hit];bary[ids]=bc;distance[ids]=d
        source_anchor[ids]=np.einsum('ni,nij->nj',bc,atlas['mappedPosition'][bt[faces[hit]]])
    tops=[load_af(bodies/f'af_top_{i:02}.json') for i in range(4)]
    legs={i:load_af(bodies/f'af_dwn_{i:02}.json') for i in (4,1)}
    if not all(compatible_occurrences(tops[1],p) for p in tops) or not compatible_occurrences(legs[4],legs[1]):raise ValueError('AF preset occurrence topology differs')
    upper=len(tops[1]['position']);lower=len(legs[4]['position'])
    np.testing.assert_array_equal(af['group'],np.array(['top']*upper+['legs']*lower))
    native=np.concatenate([tops[1]['position'],legs[4]['position']])
    np.testing.assert_allclose(af['uv'],np.concatenate([tops[1]['uv'],legs[4]['uv']]),atol=1e-7)
    # Resample the DEFORMATION, not a closest-point projection of the template.
    # Projection can collapse distinct vanilla vertices onto one AF edge.
    # Retaining the source offset extends the paired body's displacement field
    # to the old reference while leaving the garment solver itself unchanged.
    desired=rest+np.einsum('ni,nij->nj',bary,af['position'][bt[hosts]])-source_anchor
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
        take=af['group']==region;positions=np.asarray(atlas['mappedPosition'][bt[take]]/1000,'<f4');uv=np.asarray(af['uv'][take],'<f4')
        skin_map.extend(struct.pack('<i',positions.shape[0]*3));skin_map.extend(hashlib.sha256(uv.tobytes()).digest());skin_map.extend(positions.tobytes())
    (out/'VanillaAF.map.gz').write_bytes(gzip.compress(skin_map,mtime=0))
    np.savez_compressed(out/'binding.npz',sourcePosition=rest,sourceTriangles=triangles,hostFace=hosts,hostBarycentric=bary,cleanupResidualModelUnits=residual,baseTargetPosition=desired,sourceAnchor=source_anchor,sourceAnchorDistanceMm=distance)
    from reference_surface import write_obj
    from clean_reference import normals
    groups=np.where(old_hosts[triangles[:,0]]<old_upper,'top','legs')
    for name,points in [('Vanilla-Rest',rest),('Vanilla-in-AF',desired)]:
        write_obj(out/(name+'.obj'),points,triangles,normals(points,triangles)[triangles],np.zeros((nf,3,2)),groups)
    for path,sha in hashes.items():
        if digest(path)!=sha:raise ValueError('Body input changed during bake')
    report=dict(schema=1,format='AFW2 + AFS1 + AFM1',atlas=str(Path(atlas_path).resolve()),inputHashes=hashes,
                sourceVertices=len(rest),sourceTriangles=len(triangles),upperFaces=upper,lowerFaces=lower,
                vanillaTemplateTopologyAndRestPreserved=True,sourceAnchorDistanceMm=dict(maximum=float(distance.max()),median=float(np.median(distance)),p95=float(np.percentile(distance,95))),
                vanillaTemplateGeometrySha256=hashlib.sha256(np.asarray(rest,'<f8').tobytes()+np.asarray(triangles,'<i4').tobytes()).hexdigest(),
                binaryReplayMaximumMm=float(error.max()),mappingMethod='Unchanged legacy vanilla topology/rest; improved paired-body deformation resampled onto the vanilla reference, preserving its source-surface offsets',
                cleanupPolicy='Accepted Small/Medium fitting-envelope displacement retained relative to native body; other presets carry that displacement through their common topology',
                oldSolverAlgorithmChanged=False,gameModelExportValidated=False,livePluginUpdated=False,
                outputs={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('inputHashes','outputs')},indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--atlas',default='outputs/generic-body-atlas-v1/atlas.npz');p.add_argument('--af',default='outputs/af-rear-cleft-v3/af-fitting-reference.npz');p.add_argument('--bodies',default='../.work/resolver-preparation-20261118/bodies');p.add_argument('--legacy-reference',default='../FFXIVAetherform/solver/NativeMorph.map.gz');p.add_argument('--output',required=True);a=p.parse_args();bake(a.atlas,a.af,a.bodies,a.output,a.legacy_reference)
