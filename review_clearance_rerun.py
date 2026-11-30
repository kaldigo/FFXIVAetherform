"""Review a fresh batch against the old flagged regions, including explicit failures."""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from garment_analysis import digest
from review_contact_lineage import run as lineage_review
from compare_af_bases import closest_surface
from reconstruct_normal_map import geometric
from garment_transfer_clearance import unpack
from reconstruction_layers import gaps,shared_join_samples


def sample_depth(position, triangles, skin, faces):
    if not len(faces) or not len(skin):
        return dict(samples=0, interiorSamples=0, behindOver01Mm=0, maximumDepthMm=0.)
    bary = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.], [.5, .5, 0],
                     [0, .5, .5], [.5, 0, .5], [1/3]*3])
    points = np.einsum('ci,fij->fcj', bary, position[triangles[faces]]).reshape(-1, 3)
    _, f, bc = closest_surface(points, position[triangles[skin]])
    foot = np.einsum('ni,nij->nj', bc, position[triangles[skin[f]]])
    gap = np.sum((points-foot)*geometric(position, triangles[skin])[f], axis=1)
    inside = bc.min(1) > 1e-6
    return dict(samples=len(points), interiorSamples=int(inside.sum()),
                behindOver01Mm=int((inside & (gap < -.1)).sum()),
                maximumDepthMm=float(max(0, -gap[inside].min())) if inside.any() else 0.)


def run(root, compare_batch=None):
    root = Path(root)
    manifest = json.loads((root/'cases.json').read_text())
    old_root = Path('outputs/ten-neutral-mapped-v1')
    old_rows = {row['model']: row for row in json.loads((old_root/'contact-lineage-review.json').read_text())}
    new_rows = {row['model']: row for row in lineage_review(root)}
    compare_root = Path(compare_batch) if compare_batch else None
    compare_rows = ({row['model']: row for row in json.loads((compare_root/'contact-lineage-review.json').read_text())}
                    if compare_root else {})
    rows = []
    for case in manifest['cases']:
        folder = Path(case['folder'])
        path = folder/'result.json'
        if not path.exists():
            raise ValueError('Unfinished case: '+case['model'])
        result = json.loads(path.read_text())
        row = dict(model=case['model'], name=case['name'], status=result['status'],
                   seconds=result.get('seconds'), comparison=str(folder/'shape-comparison.png'))
        if result['status'] != 'current-preview-complete':
            row.update(failedStage=result.get('failedStage'), error=result.get('error'))
            rows.append(row)
            continue
        s = np.load(folder/'run/reconstruction/normal-map-reference.npz')
        final = np.load(result['finalMesh'])
        a = json.loads((folder/'run/analysis.json').read_text())
        skin = np.asarray(a['skinFace'], int)
        native = sorted(set(old_rows[case['model']]['currentRefit']['nativeClothFacesOutsideOriginalContacts']) |
                        set(new_rows[case['model']]['currentRefit']['nativeClothFacesOutsideOriginalContacts']) |
                        set(compare_rows.get(case['model'],{}).get('currentRefit',{}).get('nativeClothFacesOutsideOriginalContacts',[])))
        faces = np.flatnonzero(np.isin(s['sourceFace'], native))
        old_result = json.loads((old_root/case['model']/'result.json').read_text())
        old_mesh = np.load(old_result['finalMesh'])
        np.testing.assert_array_equal(old_mesh['triangles'], s['triangles'])
        row['sampledNativeClothFaces'] = native
        row['sameRegionDepths'] = {name: sample_depth(position, s['triangles'], skin, faces)
                                  for name, position in [('original', np.load(folder/'run/prepared/control.npz')['position']),
                                                         ('previousRefit', old_mesh['position']), ('currentRefit', final['position'])]}
        if compare_root:
            previous = json.loads((compare_root/case['model']/'result.json').read_text())
            row['comparisonBatchStatus'] = previous['status']
            if previous['status']=='current-preview-complete':
                previous_mesh=np.load(previous['finalMesh'])
                np.testing.assert_array_equal(previous_mesh['triangles'],s['triangles'])
                row['sameRegionDepths']['beforeJoinFix']=sample_depth(previous_mesh['position'],s['triangles'],skin,faces)
        row['contactLineage'] = new_rows[case['model']]
        attachment = np.load(folder/'run/refit/attachments.npz')
        prepared = unpack(attachment)
        if prepared is not None:
            w, _, fixed = prepared
            row['maximumFinalClearanceDeficitMm'] = float(max(0, (w['sourceGapMm']-gaps(final['position'], s['triangles'], w)).max()))
            skin_mask=np.zeros(len(s['triangles']),bool);skin_mask[skin]=True
            on_join=shared_join_samples(s['triangles'],skin_mask)
            row['retainedSharedJoinWitnesses']=int((on_join(w['skinFace'],w['skinBary'])|
                                                   on_join(w['clothFace'],w['clothBary'])).sum())
        row['preservation'] = result['preservation']
        row['uvAttachmentMaximumDriftMm'] = result['geometryReview']['uvAttachmentMaximumDriftMm']
        assert all(result['preservation']['payloadUnchanged'].values())
        assert result['preservation']['clothingUvUnchanged']
        assert result['preservation']['hardControlMaximumMovementMm'] < 1e-8
        assert row['uvAttachmentMaximumDriftMm'] < 1e-8
        run_report = json.loads((folder/'run/run.json').read_text())
        assert all(digest(path) == sha for path, sha in run_report['inputHashes'].items())
        render = json.loads((folder/'normal-map-render.json').read_text())
        assert render['allColumnsNormalMapped']
        assert all(digest(path) == sha for path, sha in render['inputHashes'].items())
        row['inputPreservationVerified'] = True
        row['normalMappedRenderVerified'] = True
        rows.append(row)
    report = dict(cases=rows, complete=sum(row['status'] == 'current-preview-complete' for row in rows),
                  failed=sum(row['status'] != 'current-preview-complete' for row in rows),
                  originalRefitBaseline=str(old_root),
                  comparisonBatch=str(compare_root) if compare_root else None,
                  scope='Frozen solver for this batch with saved analysis and constraints, neutral reconstruction, original normal maps. The union of flagged native regions in the original baseline, optional comparison batch and fresh batch is sampled on the same source faces. Signed interior-foot samples are localized measurements, not exhaustive collision certification. Failed cases are explicit; no old render is substituted.')
    (root/'clearance-comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 21)
    cards = []
    for n in range(2):
        sheet = Image.new('RGB', (1440, 5*375+60), '#18202a')
        draw = ImageDraw.Draw(sheet)
        for j, row in enumerate(rows[n*5:n*5+5]):
            path = root/row['model']/'contact-row.png'
            y = j*375
            draw.text((12, y+5), row['name'], fill='white', font=font)
            if row['status'] == 'current-preview-complete':
                sheet.paste(Image.open(path), (0, y+35))
            else:
                draw.text((20, y+90), 'STOPPED AT '+str(row['failedStage']).upper(), fill='#ff8c8c', font=font)
                draw.text((20, y+125), row['error'], fill='#ff8c8c', font=font)
                draw.text((20, y+160), 'No final refit generated. Previous accepted meshes unchanged.', fill='white', font=font)
        draw.text((12, 5*375+10), 'Fresh rerun: original front / AF front / original rear / AF rear. Original normal maps ON.', fill='white', font=font)
        sheet.save(root/f'contact-sheet-{n+1}.png')
    for row in rows:
        title = html.escape(row['name'])
        if row['status'] == 'current-preview-complete':
            depths = row['sameRegionDepths']
            text = ('Same-region maximum sampled depth: original %.3f mm; original refit baseline %.3f mm; fresh %.3f mm.' %
                    tuple(depths[key]['maximumDepthMm'] for key in ['original', 'previousRefit', 'currentRefit']))
            if 'beforeJoinFix' in depths:
                text += ' Before the shared-join fix: %.3f mm.' % depths['beforeJoinFix']['maximumDepthMm']
            picture = f'<img src="{row["model"]}/shape-comparison.png">'
        else:
            text = 'STOPPED at '+str(row['failedStage'])+': '+row['error']
            picture = '<p>No final mesh or substituted old render.</p>'
        cards.append(f'<section><h2>{title}</h2><p>{html.escape(text)}</p>{picture}</section>')
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Fresh clearance rerun</title><style>body{background:#18202a;color:#edf2f7;font:17px system-ui;max-width:1550px;margin:auto;padding:24px}img{width:100%}section{border-top:1px solid #556577;margin:30px 0}</style><h1>Fresh ten-outfit clearance rerun</h1><p>'+html.escape(report['scope'])+'</p>'+''.join(cards), encoding='utf-8')
    print(json.dumps(dict(complete=report['complete'], failed=report['failed'],
                         cases=[{k: row[k] for k in ['name', 'status', 'sameRegionDepths', 'error'] if k in row} for row in rows]), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('--compare-batch')
    args=parser.parse_args()
    run(args.root,args.compare_batch)
