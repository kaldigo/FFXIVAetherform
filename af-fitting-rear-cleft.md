# Rear-cleft fitting bridge: first candidate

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
