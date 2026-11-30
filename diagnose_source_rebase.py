"""Isolate the two source frames in the saved transfer; never update working fits.

Rebasing is a causal probe, not an approved replacement correspondence. In
particular it changes the source endpoint of UV attachments while retaining
their target address. Report the resulting movements rather than treating the
probe as preserving the original complete skin attachment contract.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from PIL import Image, ImageDraw, ImageFont

from garment_analysis import digest
from garment_geometry import operator
from diagnose_2b_initial_transfer import split_transfer, edge_pairs, geometric_face_normals
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration, material_frames
from compare_rebuilt_material_normals import MaterialSampler
from review_garment_batch import bounds_for
from surface_diagnostics import raster


def run(output):
    out = Path(output)
    if out.exists():
        raise ValueError('Use a fresh diagnostic directory')
    root = Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn')
    paths = [root/'run/reconstruction/normal-map-reference.npz',
             root/'run/bindings/bindings.npz', root/'run/analysis.json',
             root/'run/refit/attachments.npz', root/'run/deformation/mesh.npz',
             Path('outputs/generic-body-atlas-v1/atlas.npz'), root/'config.json']
    hashes = {str(path): digest(path) for path in paths}
    s, b, atlas = np.load(paths[0]), np.load(paths[1]), np.load(paths[5])
    analysis = json.loads(paths[2].read_text())
    cfg = json.loads(paths[6].read_text())
    p, t = s['position'], s['triangles']
    A, T, R = b['sourceAnchor'], b['targetAnchor'], b['bodyRotation']
    B = np.einsum('ni,nij->nj', b['bodyBary'],
                  atlas['mappedPosition'][atlas['bodyTriangles'][b['bodyFace']]])
    L, mass = operator(p, t)
    Q = diags(mass) + 18.**2*L
    pins = np.flatnonzero(b['uvBackedVertex'])
    free = np.flatnonzero(~b['uvBackedVertex'])
    factor = splu(Q[free][:, free].tocsc())

    def screen(delta):
        result = delta.copy()
        result[free] = factor.solve(mass[free, None]*delta[free] - Q[free][:, pins]@delta[pins])
        return result

    old = split_transfer(p, b)[0]['combined']
    saved = np.load(paths[3])['initialBodyRotationPosition']
    np.testing.assert_allclose(old, saved, atol=1e-10, rtol=0)
    np.testing.assert_allclose(screen(T-A), b['effectiveTargetAnchor']-A, atol=1e-9, rtol=0)
    anchor_change = screen(T-B)-screen(T-A)
    offset_change = np.einsum('nij,nj->ni', R, A-B)-(A-B)
    versions = dict(source=p, original=old, anchorRebased=old+anchor_change,
                    offsetRebased=old+offset_change, bothRebased=old+anchor_change+offset_change)
    np.testing.assert_allclose(versions['bothRebased'],
                               B+screen(T-B)+np.einsum('nij,nj->ni', R, p-B), atol=1e-9, rtol=0)
    skin = np.zeros(len(t), bool)
    skin[analysis['skinFace']] = True
    edges, pairs = edge_pairs(t, skin)
    marked = np.array([1713, 1927])  # Existing user-region diagnostic, not used to fit a probe.
    center = p[t[marked]].mean((0, 1))
    local = np.linalg.norm(p[edges].mean(1)-center, axis=1) < 25
    base_normal = geometric_face_normals(p, t)
    def turns(q):
        n = geometric_face_normals(q, t)
        return np.degrees(np.arccos(np.clip(np.sum(n[pairs[:, 0]]*n[pairs[:, 1]], axis=1), -1, 1)))
    # Select the largest *increase* throughout the original diagnostic region,
    # rather than assuming its old hand-selected UV-boundary edge is the fold.
    ids = np.flatnonzero(local)
    main_edge = ids[np.argmax((turns(old)-turns(p))[ids])]
    main_faces = pairs[main_edge]
    main_vertices = np.unique(t[main_faces])
    assert b['uvBackedVertex'][main_vertices].all()
    estimated_reset = old.copy()
    estimated_reset[free] = p[free]
    np.testing.assert_array_equal(estimated_reset[t[main_faces]], old[t[main_faces]])
    measurements = {}
    for key, q in versions.items():
        n = geometric_face_normals(q, t)
        turn = np.degrees(np.arccos(np.clip(np.sum(n[pairs[:, 0]]*n[pairs[:, 1]], axis=1), -1, 1)))
        move = np.linalg.norm(q-old, axis=1)
        measurements[key] = dict(
            markedTurnDegrees=float(np.degrees(np.arccos(np.clip(n[marked[0]]@n[marked[1]], -1, 1)))),
            principalFoldTurnDegrees=float(turns(q)[main_edge]),
            localP95TurnDegrees=float(np.percentile(turn[local], 95)),
            localMaxTurnDegrees=float(turn[local].max()),
            allSkinP95TurnDegrees=float(np.percentile(turn, 95)),
            reversedSkinFacesAgainstSource=int((np.sum(n*base_normal, axis=1)[skin] < 0).sum()),
            maximumChangeFromOriginalMm=float(move.max()),
            maximumChangeAtNativeUvVertexMm=float(move[pins].max()))

    # Independent rigid-input control. Perfect target data must preserve shape.
    rigid = []
    pivot = np.array([0., 850., 0.])
    for angle in [0., 5., 10., 20.]:
        theta = np.radians(angle)
        rotation = np.array([[1., 0., 0.], [0., np.cos(theta), -np.sin(theta)],
                             [0., np.sin(theta), np.cos(theta)]])
        target = (A-pivot)@rotation.T+pivot
        expected = (p-pivot)@rotation.T+pivot
        result = A+screen(target-A)+(p-A)@rotation.T
        n = geometric_face_normals(result, t)
        rigid.append(dict(rotationDegrees=angle,
                          maximumPositionErrorMm=float(np.linalg.norm(result-expected, axis=1).max()),
                          markedTurnDegrees=float(np.degrees(np.arccos(np.clip(n[marked[0]]@n[marked[1]], -1, 1))))))

    records = {}
    for i in sorted(set([1441, 1452, 1453, 3709, 3708, 3816, 6390, 305, 1398]+main_vertices.tolist())):
        records[str(i)] = dict(nativeUv=bool(b['uvBackedVertex'][i]),
                               sourceAnchor=A[i].tolist(), mappedSource=B[i].tolist(),
                               mismatchMm=float(np.linalg.norm(A[i]-B[i])),
                               anchorOnlyChangeMm=anchor_change[i].tolist(),
                               offsetOnlyChangeMm=offset_change[i].tolist())
    report = dict(inputHashes=hashes, measurements=measurements, markedVertexRecords=records,
                  rigidControl=rigid, localEdges=int(local.sum()),
                  principalFold=dict(edge=edges[main_edge].tolist(), faces=main_faces.tolist(),
                                     vertices=main_vertices.tolist(), allNativeUvPinned=True,
                                     selection='Maximum increase from source turn across every edge in the original 25 mm diagnostic region.',
                                     resettingEveryEstimatedVertexChangesTheseFacesMm=0.),
                  operation='Only substitute paired wrapped-source positions for native source positions; target addresses, targets, rotations, UV masks, topology and source gear unchanged.',
                  conclusion='The principal fold is already in hard UV-backed initial positions, not a face crossing the gear UV/estimated boundary. Mixed source frames in the anchor displacement measurably amplify it. Resetting all estimated vertices cannot change these fully pinned faces. This is not proof that all remaining waviness has this cause.',
                  limitations=['Diagnostic changes source endpoints of native attachments; it is not an accepted fit.',
                               'Full-body skin p95 turn is slightly worse; no general production fix is adopted.',
                               'Working meshes, atlas and mappings are unchanged.'])
    out.mkdir()
    np.savez_compressed(out/'ablation.npz', **versions, sourceAnchor=A, pairedSource=B,
                        anchorChange=anchor_change, offsetChange=offset_change)
    render(out, s, cfg, skin, versions)
    assert hashes == {str(path): digest(path) for path in paths}
    report['inputHashesUnchanged'] = True
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(principalFold=report['principalFold'], measurements=measurements, rigidControl=rigid, inputHashesUnchanged=True), indent=2))


def render(out, s, cfg, skin, versions):
    t = s['triangles']
    c = s['position'][t].mean(1)
    roi = (c[:, 1] > 790) & (c[:, 1] < 965) & (abs(c[:, 0]) < 190) & (abs(c[:, 2]) < 135)
    zoom = (c[:, 1] > 820) & (c[:, 1] < 885) & (abs(c[:, 0]) < 60) & (c[:, 2] < -20)
    colors = np.where(skin[:, None], [111, 173, 195], [220, 180, 115])
    field = GearNormalField(s, cfg['snapshot'], cfg['assets'])
    signs = calibration(s, field)
    keys = ['source', 'original', 'anchorRebased', 'bothRebased']
    titles = ['Source reconstruction', 'Original initial transfer', 'Consistent anchor displacement', 'Consistent source in both terms']
    geon = {key: normals(versions[key], t)[t] for key in keys}
    samplers = {key: MaterialSampler(s, field, material_frames(versions[key], t, s, field, signs)[0]) for key in keys}
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 18)
    for mask, views, prefix in [(roi, ['front', 'back', 'side'], 'full'), (zoom, ['back'], 'crease')]:
        faceids = np.flatnonzero(mask)
        points = np.concatenate([versions[key][np.unique(t[mask])] for key in keys])
        for mapped in [False, True]:
            image = Image.new('RGB', (2000, 440*len(views)+100), '#18202a')
            draw = ImageDraw.Draw(image)
            for row, view in enumerate(views):
                bounds = bounds_for(points, view)
                if view == 'back':
                    bounds = (-bounds[1], -bounds[0], bounds[2], bounds[3])
                for col, key in enumerate(keys):
                    def sample(f, bary):
                        return samplers[key].sample(faceids[f], bary)
                    layer, _, _ = raster(versions[key][t[mask]], view, bounds, (500, 390),
                                         vertex_normals=geon[key][mask],
                                         normal_sampler=sample if mapped else None,
                                         face_colors=colors[mask], tight_bounds=True)
                    image.paste(layer, (500*col, 440*row+38))
                    draw.text((500*col+8, 440*row+8), view.title()+' / '+titles[col], font=font, fill='white')
            draw.text((12, 440*len(views)+8), 'Original normal maps ON.' if mapped else 'Normal maps OFF; freshly recalculated geometric smooth normals.', font=font, fill='white')
            draw.text((12, 440*len(views)+42), 'Causal source-frame probes only. Target UV addresses, target anchors and rotations unchanged; working meshes unchanged.', font=font, fill='white')
            image.save(out/(prefix+('-mapped.png' if mapped else '-geometry.png')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    run(parser.parse_args().output)
