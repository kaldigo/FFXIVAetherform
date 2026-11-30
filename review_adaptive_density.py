"""Matched high-resolution fit comparisons for a spatial-density trial."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from garment_simplification import surface_distances, stats
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration, material_frames, MaterialSampler
from render_density_reduction import wireframe
from review_garment_batch import bounds_for
from surface_diagnostics import raster


def review(trial, baseline, model):
    trial, baseline = Path(trial), Path(baseline)
    cfg = json.loads((trial / 'config.json').read_text())
    candidates = [('Uniform 2x', baseline / '2x/new' / model),
                  ('Uniform 4x', baseline / '4x/new' / model),
                  ('Adaptive 4x', trial)]
    datasets = []
    for label, folder in candidates:
        result = json.loads((folder / 'result.json').read_text())
        mesh = dict(np.load(result.get('finalHighMesh', result.get('finalMesh'))))
        source = dict(np.load(folder / 'geometry/reconstruction/normal-map-reference.npz'))
        field = GearNormalField(source, cfg['snapshot'], cfg['assets'])
        frames, _ = material_frames(mesh['position'], mesh['triangles'], source, field, calibration(source, field))
        sampler = MaterialSampler(source, field, frames)
        analysis = json.loads((folder / 'geometry/analysis.json').read_text())
        material = source['sourceMaterial'][source['sourceFace']]
        colors = np.array([[111, 173, 195] if analysis['materialRoles'][str(int(m))]['role'] == 'skin'
                           else [220, 180, 115] for m in material])
        datasets.append((label, mesh, source, sampler, colors))
    points = np.concatenate([d[1]['position'] for d in datasets])
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 18)
    sheets = {name: Image.new('RGB', (1350, 1200), '#18202a') for name in ['mapped', 'wire']}
    for col, (label, mesh, source, sampler, colors) in enumerate(datasets):
        for row, view in enumerate(['front', 'back', 'side']):
            bounds = bounds_for(points, view)
            if view == 'back':
                bounds = (-bounds[1], -bounds[0], bounds[2], bounds[3])
            triangles = mesh['position'][mesh['triangles']]
            layer, pixels, bary = raster(triangles, view, bounds, (450, 340), normal_sampler=sampler.sample,
                                         face_colors=colors, tight_bounds=True)
            wire = wireframe(layer, triangles, view, bounds, pixels, bary)
            for name, image in sheets.items():
                image.paste(layer if name == 'mapped' else wire, (col * 450, 45 + row * 375))
                ImageDraw.Draw(image).text((col * 450 + 8, 10 + row * 375),
                                           f'{view.title()} / {label} / {len(mesh["triangles"]):,} tris', font=font, fill='white')
    for name, image in sheets.items():
        ImageDraw.Draw(image).text((12, 1170), 'High-resolution fits before final reduction. Original normal maps ON; matched cameras and light.', font=font, fill='white')
        image.save(trial / f'comparison-{name}.png')
    a, b = datasets[1], datasets[2]
    regions = []
    for d in [a, b]:
        assert np.isfinite(d[1]['position']).all()
    ak = np.c_[a[2]['sourceMaterial'][a[2]['sourceFace']], a[2]['sourceMesh'][a[2]['sourceFace']]]
    bk = np.c_[b[2]['sourceMaterial'][b[2]['sourceFace']], b[2]['sourceMesh'][b[2]['sourceFace']]]
    for key in np.unique(ak, axis=0):
        ia = np.flatnonzero(np.all(ak == key, axis=1))
        ib = np.flatnonzero(np.all(bk == key, axis=1))
        if not len(ib):
            raise ValueError('Missing adaptive material/part domain')
        qa = a[1]['position'][a[1]['triangles'][ia]]
        qb = b[1]['position'][b[1]['triangles'][ib]]
        budget = max(10, round(2500 * len(ia) / len(ak)))
        sa = np.unique(np.linspace(0, len(qa)-1, min(len(qa), budget), dtype=int))
        sb = np.unique(np.linspace(0, len(qb)-1, min(len(qb), budget), dtype=int))
        regions.append(dict(material=int(key[0]), sourcePart=int(key[1]),
                            uniformToAdaptiveMm=stats(surface_distances(qa[sa].mean(1), qb)),
                            adaptiveToUniformMm=stats(surface_distances(qb[sb].mean(1), qa))))
    (trial / 'comparison-report.json').write_text(json.dumps(dict(regions=regions,
        scope='Deterministic triangle-centre samples against exact nearest surface within native material/part domains. Static candidate; not a shape-error guarantee or movement test.'), indent=2))
    print(json.dumps(regions, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial', required=True)
    p.add_argument('--baseline', required=True)
    p.add_argument('--model', required=True)
    a = p.parse_args()
    review(a.trial, a.baseline, a.model)
