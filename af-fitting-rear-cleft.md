# Rear-cleft fitting bridge: first candidate

## Accepted combined mesh and full review

The user accepted rear v2, including its narrower lower junction. `af-fitting-mesh.json` now selects the complete accepted fitting mesh: breast v2, genital v6 and rear v2. `af-fitting-mesh-rear-v2.json` records this checkpoint. The original front-only checkpoint and both rear trials remain intact; accepting v2 changes no mesh coordinates.

`review_af_fitting_body.py` follows the selected manifest and renders the full available AF body in matched front/rear/side views. It also renders the joined lower surface from the front, rear and underside, a centre cutaway, and an unsmoothed centre section through the actual triangles. The native head, hands and feet are separate parts and are not included in this fitting body asset. Render outputs are `af-fitting-full-body.png`, `af-fitting-lower-joins.png` and `af-fitting-joined-centre-section.png`, next to the selected mesh. All use recalculated geometry normals without a normal-map texture.

```powershell
C:/Python310/python.exe review_af_fitting_body.py
```

The trial history below describes preparation before acceptance.

## Lower-junction taper: v2

The user found the main cleft satisfactory but requested a slightly narrower lower junction. `taper_af_rear_junction.py` applies a localized taper to the lower side shoulders, retaining the centre strip (local |U| <= 9 mm) and main bridge (local S >= 5 mm) exactly. It reduces the bridge's outward displacement toward the original retained body by up to 55 percent within the taper region. The chart coordinates remain unchanged; the analytical taper fades with a quintic smoothstep, and the resulting surface retains native triangle segmentation.

Only 18 vertices change from rear v1, by at most **1.128 mm**. This is a modest adjustment for visual review. It preserves the accepted front, outer butt profile and main bridge positions; normals and landmark coordinates are updated. No new self-intersections appear, and independent attribute, normal and export checks pass. Twenty-two focused tests pass.

`af-fitting-rear-candidate.json` now selects v2; the previous candidate is archived in `af-fitting-rear-candidate-v1.json`. The accepted front selection remains unchanged. V2 outputs are under `outputs/af-rear-cleft-v2/`, including the close rear/underside comparison `rear-junction-detail.png`.

```powershell
C:/Python310/python.exe taper_af_rear_junction.py
C:/Python310/python.exe review_af_rear_cleft.py outputs/af-rear-cleft-v2
C:/Python310/python.exe audit_af_rear_cleft.py outputs/af-rear-cleft-v2
```

## Original rear trial

The user accepted genital v6 and requested a curved rear fitting surface that does not enter the cleft deeply. `af-fitting-mesh.json` and `af-fitting-mesh-genital-v6.json` retain the accepted front stage. The separate `af-fitting-rear-candidate.json` identifies this rear trial; it is not yet accepted.

Without a garment reference, the surrounding cheek positions and slopes provide the boundary evidence. A quartic transverse guide matches estimated side positions and slopes across a 70 mm span, with its centre 6 mm inward from the average guide endpoints. This depth is a trial parameter, not a measured underwear thickness or anatomical target. The resulting mesh sections include the collar transition, so their actual depth varies along the body.

An oblique chart unfolds the connected rear disk, including the inward anal detail, without changing AF connectivity. A two-ring collar remains fixed. A biharmonic residual blends the guide into this collar; the central main-cleft band follows the guide. Extending that hard guide underneath produced a ridge, so the lower transition instead uses the residual continuation. The lower junction remains the area needing closest visual review.

## Checks

- 656 patch vertices, 1,216 patch triangles; 400 vertices move, 256 collar vertices remain fixed.
- Largest displacement is 39.512 mm, as the deep original cleft is brought out toward the bridge. This is not an offset applied to the whole butt.
- Accepted genital positions, breasts and breast normals, outer cheek vertices at |X| >= 40 mm, and the thigh gap below Y 840 mm remain exact.
- AF vertex/face order, UVs, weights, source identities and 948 point addresses remain unchanged. Landmark coordinates follow the candidate surface.
- No new triangle intersection pairs; the 17 pre-existing waist/knee seam contacts remain.
- Independent normals and OBJ replay pass. The smallest edited triangle area is 0.000003245 mm²: the densely packed native detail leaves very small triangles after unfolding. They are nonzero, but this candidate has not undergone a later wrap-quality assessment.
- 21 focused tests pass, including bridge endpoint/slope continuity and a curved centre without a local peak.

The plots show geometry with recalculated normals and no normal-map texture. Orange sections are the accepted parent; green sections are the candidate. Review the rear, underside and centre cutaway together, particularly the bottom of the bridge.

## Reproduce

From this repository with the existing Python/SciPy environment:

```powershell
C:/Python310/python.exe prepare_af_rear_cleft.py
C:/Python310/python.exe review_af_rear_cleft.py
C:/Python310/python.exe audit_af_rear_cleft.py
C:/Python310/python.exe -m unittest test_af_rear_cleft test_af_broad_curve test_af_tight_cover test_af_fitting_genital test_af_fitting_chest test_af_comparison test_reference_surface -q
```

Outputs are local under `outputs/af-rear-cleft-v1/`. This writes the separate candidate manifest, leaving the accepted selection unchanged. Code, notes and manifests are published; game-derived meshes and renders stay outside Git.
