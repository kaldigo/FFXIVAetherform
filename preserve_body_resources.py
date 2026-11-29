"""Create or independently verify a versioned, self-contained body resource bundle."""
import argparse,hashlib,importlib.metadata,json,platform,shutil,subprocess,zipfile
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
DEFAULT=ROOT.parent/'AF Refit Resources'/'body-correspondence-v1'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify(folder):
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text())
    for name,row in manifest['files'].items():
        assert sha(folder/name)==row['sha256'],name
    d=np.load(folder/'correspondence/Body-Correspondence.npz');af=np.load(folder/'references/AF-Fitting-reference.npz');vf=np.load(folder/'references/Vanilla-4x-reference.npz')
    np.testing.assert_array_equal(d['afTriangles'],af['triangles']);np.testing.assert_array_equal(d['afModelUv'],af['uv'])
    np.testing.assert_array_equal(d['afFittingPosition'],af['position']);np.testing.assert_array_equal(d['vanillaPosition'],vf['position'])
    replay=np.einsum('ni,nij->nj',d['vanillaBary'],d['vanillaPosition'][d['vanillaTriangles'][d['vanillaFace']]])
    np.testing.assert_allclose(replay,d['afAtVanillaPosition'],atol=1e-8,rtol=0)
    np.testing.assert_allclose(d['afFittingPosition']+d['afToVanillaDelta'],d['afAtVanillaPosition'],atol=1e-10,rtol=0)
    np.testing.assert_allclose(d['afAtVanillaPosition']+d['vanillaToAfDelta'],d['afFittingPosition'],atol=1e-10,rtol=0)
    assert np.bincount(d['confidenceClass'],minlength=4).tolist()==[7457,1600,1934,1298]
    print(json.dumps(dict(verifiedFiles=len(manifest['files']),afVertices=len(d['afFittingPosition']),afTriangles=len(d['afTriangles']),vanillaVertices=len(d['vanillaPosition']),vanillaTriangles=len(d['vanillaTriangles']),selfContainedSurfaceReplay=True,morphRoundTrip=True),indent=2),flush=True)
    return manifest

def build(folder):
    import build_hybrid_uv_map as h
    folder=Path(folder).resolve()
    if folder.exists():raise FileExistsError(f'Resource version already exists; use --verify or a new destination: {folder}')
    folder.mkdir(parents=True);files={};source_hashes={}
    def copy(source,name):
        source=ROOT/source;target=folder/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target);value=sha(source);assert sha(target)==value
        files[name]=dict(sha256=value,bytes=target.stat().st_size,source=str(source));source_hashes[str(source)]=value
    assets={
      'outputs/af-rear-cleft-v3/AF-Fitting-Small-MediumB.obj':'meshes/AF-Fitting-original-shape.obj',
      'outputs/fixed-corner-wrap-v1/AF-on-Vanilla-wrapped.obj':'meshes/AF-Topology-at-Vanilla-shape.obj',
      'outputs/bra-postprocess-v5/vanilla-body-fit.obj':'meshes/Vanilla-Fitting-4x.obj',
      str(h.AF):'references/AF-Fitting-reference.npz',str(h.VF):'references/Vanilla-4x-reference.npz',
      'outputs/fixed-corner-wrap-v1/mapping.npz':'correspondence/Wrap-mapping-original.npz',
      'outputs/fixed-corner-wrap-v1/CornerBindings.csv':'correspondence/CornerBindings.csv',
      'outputs/uv-boundary-alignment-v1/aligned-uv.npz':'uv-evidence/Aligned-AF-correspondence-UV.npz',
      'outputs/uv-boundary-alignment-v1/registered-donors.npz':'uv-evidence/Registered-donors.npz',
      'outputs/donor-lookup-v1/boundary-donors.npz':'uv-evidence/Boundary-conforming-donors.npz',
      'outputs/summer-uv-review/requested-donor-uv-arrays.npz':'uv-evidence/Original-donor-UV-arrays.npz',
      'outputs/af-rear-cleft-v3/AF-Fitting.points.json':'legacy-landmarks/AF-Fitting.points.json',
      'outputs/bra-postprocess-v5/Vanilla-BodyFit.points.json':'legacy-landmarks/Vanilla-Fitting.points.json',
      'outputs/af-rear-cleft-v3/af-fitting-landmarks.npz':'legacy-landmarks/AF-landmarks.npz',
      'outputs/bra-postprocess-v5/paired-landmarks-candidate.npz':'legacy-landmarks/Vanilla-paired-landmarks.npz',
      'outputs/fixed-corner-wrap-v1/report.json':'validation/Wrap-report.json',
      'outputs/constrained-donor-map-v5/report.json':'validation/Donor-map-report.json',
      'outputs/constrained-donor-map-v5/geometry-review.json':'validation/Donor-geometry-review.json',
      'outputs/lower-intersection-audit-v1/report.json':'validation/Seam-contact-audit.json',
      'outputs/donor-lookup-v1/report.json':'validation/Donor-continuation-report.json',
      'outputs/uv-boundary-alignment-v1/alignment-report.json':'validation/UV-alignment-report.json',
      'outputs/fixed-corner-wrap-v1/triangle-crossings.npy':'validation/Inclusive-contact-pairs.npy',
      'outputs/fixed-corner-wrap-v1/full-mesh-test-grid.png':'previews/Full-mesh-test-grid.png',
      'outputs/fixed-corner-wrap-v1/test-grid-comparison.png':'previews/Join-grid-comparison.png',
      'outputs/fixed-corner-wrap-v1/full-mesh-surface.png':'previews/Full-mesh-surface.png',
      'outputs/fixed-corner-wrap-v1/mapping-methods.png':'previews/Mapping-confidence.png',
      'outputs/constrained-donor-map-v5/armpit-before-after.png':'previews/Donor-boundary-repair.png',
      'outputs/lower-intersection-audit-v1/lower-body-flag-locations.png':'previews/Seam-contact-locations.png',
      'outputs/uv-boundary-alignment-v1/boundary-alignment-comparison.png':'previews/UV-boundary-alignment.png',
    }
    for source,name in assets.items():copy(source,name)
    for source in ['af-fitting-mesh.json','fixed-corner-wrap-candidate.json','constrained-donor-mapping-candidate.json','lower-intersection-audit.json','summer-outfit-uv-donors.md']:
        copy(source,'provenance/'+source)
    m=np.load(folder/'correspondence/Wrap-mapping-original.npz');af=np.load(folder/'references/AF-Fitting-reference.npz');vf=np.load(folder/'references/Vanilla-4x-reference.npz')
    flat,native_uv,valid=h.native_material_surface(vf);valid&=(vf['originalWorkingFace']>=0)&np.char.endswith(vf['group'],'_skin')
    confidence=np.where(m['lockedNativeCornerVertex'],0,np.where(m['donorGuidedVertex'],1,np.where(m['mode']==2,3,2))).astype(np.uint8)
    np.savez_compressed(folder/'correspondence/Body-Correspondence.npz',
       afFittingPosition=af['position'],afAtVanillaPosition=m['mappedPosition'],afTriangles=af['triangles'],afModelUv=af['uv'],afCorrespondenceUv=m['alignedUv'],afGroup=af['group'],afWeights=af['weights'],afBoneNames=af['boneNames'],
       vanillaPosition=vf['position'],vanillaTriangles=vf['triangles'],vanillaModelUv=vf['uv'],vanillaNativeSkinUv=native_uv,vanillaHasNativeSkinUv=valid,vanillaFlatCarrier=flat,vanillaGroup=vf['group'],vanillaFace=m['vanillaFace'],vanillaBary=m['vanillaBary'],
       confidenceClass=confidence,lockedNativeVertex=m['lockedNativeCornerVertex'],lockedDonorVertex=m['donorGuidedVertex'],lockedMappedVertex=m['lockedUvGuidedVertex'],nativeCornerHasReference=m['cornerHasNativeReference'],nativeCornerTargetPosition=m['cornerTargetPosition'],donorCornerSource=m['donorCornerOwner'],donorCornerTargetPosition=m['donorCornerTargetPosition'],donorVertexSource=m['donor'],centreConstrainedVertex=m['centreConstrainedVertex'],testGrid=m['testGrid'],
       afToVanillaDelta=m['mappedPosition']-af['position'],vanillaToAfDelta=af['position']-m['mappedPosition'])
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    subprocess.run(['git','archive','--format=zip','--output',str(folder/'provenance/Repository-source.zip'),commit],cwd=ROOT,check=True)
    packages={name:importlib.metadata.version(name)for name in ['numpy','scipy','pillow','shapely','triangle']}
    (folder/'README.md').write_text(f'''# AF / vanilla body resources — v1

Preserved 2026-11-29 as a reusable baseline, independent of later refit work. Source code commit: `{commit}`. Coordinates are world XYZ in millimetres. Arrays use zero-based triangle and vertex indices; OBJ indices are one-based.

## Meshes

- `meshes/Vanilla-Fitting-4x.obj`: cleaned, static vanilla wrap reference (48,234 vertices / 96,290 triangles), including flap removal and accepted body-specific cleanup.
- `meshes/AF-Topology-at-Vanilla-shape.obj`: completed wrapped AF mesh at the vanilla surface (12,289 vertices / 24,290 triangles). Its corners lie on vanilla; larger flat facets need not coincide between corners.
- `meshes/AF-Fitting-original-shape.obj`: accepted AF fitting shape, Small chest / Medium B legs, Hip Dips OFF / Soft Butt OFF, with accepted breast and lower-body fitting envelopes. The two AF meshes have matching vertex and ordered triangle identity; they are a morph pair. These are fitting surfaces, not untouched display bodies.

## Standalone correspondence

Load `correspondence/Body-Correspondence.npz` with NumPy. It contains both AF shapes, original AF UVs/weights/bone names, vanilla 4x geometry, actual retained vanilla skin UV witnesses and their validity mask, the flat carrier, and every AF vertex's vanilla triangle/barycentric address. Surface replay is:

```python
import numpy as np
d = np.load("correspondence/Body-Correspondence.npz")
p = np.einsum("ni,nij->nj", d["vanillaBary"],
              d["vanillaPosition"][d["vanillaTriangles"][d["vanillaFace"]]])
```

`afToVanillaDelta` and `vanillaToAfDelta` act on the AF vertex order. They are opposite position deltas; vanilla's high-density topology is not a morph target for the AF topology. Source AF deformation data is retained in the reference NPZ; static vanilla fitting data is not intended to animate the AF body.

`confidenceClass` is per AF vertex: 0 = native UV-backed (7,457); 1 = donor continuation (1,600); 2 = wrapped small-gap estimate (1,934); 3 = wrapped crotch/local-grid estimate (1,298). All 9,057 mapped corners stayed fixed during final wrapping. `CornerBindings.csv` retains per-corner routes and source evidence. `afCorrespondenceUv` is the corrected lookup field; `afModelUv` remains the original texture layout. `vanillaModelUv` includes clothing/constructed regions and must not be treated as uniform native skin UV evidence: use `vanillaHasNativeSkinUv` with `vanillaNativeSkinUv`.

This is a full-body **surface correspondence resource**, not a baked texture-conversion image or independently verified skin UV chart for hidden areas. Native skin alignment is UV-backed. Donor and local-grid regions remain estimated. It can support future skin transfer and refit tooling; texture orientation, missing regions and fine alignment must be handled by that consumer.

## Validation and provenance

No orientation/collapse flags or newly introduced intersection pairs were found by final wrapping. The 341 inclusive lower-body flags were audited: 323 point/edge contacts, 18 knee seam overlaps with maximum face intrusion 0.00014022 mm. The user accepted these as negligible. The crotch centre trace remains centred. Reports and previews are frozen here. The latest wrap is preserved for review and reuse; this archive does not silently change any earlier source-mesh acceptance.

`legacy-landmarks/` holds older 948-pair landmark evidence for historical reuse. It is superseded by the dense UV/corner correspondence and is not the authoritative current map. `uv-evidence/` preserves the aligned UV field and donor inputs/continuation. `provenance/Repository-source.zip` freezes tracked scripts, tests and notes. Code that rebuilds the original game extractions still needs its historical inputs; using or verifying this bundle does not.

`manifest.json` records SHA-256 hashes, source paths and versions. The adjacent versioned ZIP is a second local copy of this directory. The packager refuses to overwrite an existing version. Verify with the preserved `preserve_body_resources.py --verify --destination <this folder>` after extracting the source snapshot, or check the manifest hashes directly. Verification reads only this bundle and requires NumPy plus the Python standard library.

Recorded environment: Python {platform.python_version()}; {json.dumps(packages,sort_keys=True)}.
''',encoding='utf-8')
    for path in sorted(folder.rglob('*')):
        if path.is_file()and path.relative_to(folder).as_posix()not in files:
            files[path.relative_to(folder).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size,source='Derived snapshot / bundled documentation')
    manifest=dict(schema=1,resourceVersion='body-correspondence-v1',createdUtc=datetime.now(timezone.utc).isoformat(),codeCommit=commit,python=platform.python_version(),packages=packages,confidenceClasses={'0':'native_uv','1':'donor_continuation','2':'wrapped_gap','3':'wrapped_crotch_grid'},files=files)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');verify(folder)
    archive=folder.with_suffix('.zip')
    if archive.exists():raise FileExistsError(archive)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for path in sorted(folder.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(folder).as_posix())
    with zipfile.ZipFile(archive)as z:
        assert z.testzip()is None
        for name,row in files.items():assert hashlib.sha256(z.read(name)).hexdigest()==row['sha256'],name
        assert z.read('manifest.json')==(folder/'manifest.json').read_bytes()
    assert all(sha(path)==value for path,value in source_hashes.items())
    index=dict(role='Preserved reusable AF / vanilla body correspondence resources',resourceVersion='body-correspondence-v1',localFolder=str(folder),manifestSha256=sha(folder/'manifest.json'),archive=str(archive),archiveSha256=sha(archive),archiveBytes=archive.stat().st_size,codeCommit=commit,files=len(files),sourceFilesUnchanged=True,selfContainedBundleVerified=True,confidenceCounts=[7457,1600,1934,1298],note='Game-derived resources stay in the local versioned bundle; index, preservation script and notes are tracked in refit-tool.')
    (ROOT/'body-resources-v1.json').write_text(json.dumps(index,indent=2)+'\n');print(json.dumps(index,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--destination',type=Path,default=DEFAULT);parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    verify(args.destination)if args.verify else build(args.destination)
