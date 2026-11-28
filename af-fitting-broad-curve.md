# Broad genital fitting curve: v6

The user's red annotation clarified the required overall shape: a broad continuous curve with gradually changing slope. It is not a coordinate target to trace. V5 still retained shelves and a sharper bend because local coverage constraints let original anatomical detail dictate the envelope.

`smooth_af_genital_curve.py` replaces those interior constraints with one cubic longitudinal guide, fitted to uniformly sampled sections from v5. A smooth transverse polynomial supplies widthwise curvature. A biharmonic residual joins the guide to the unchanged outer collar. The central band follows the guide; individual original crests no longer require clearance. This remains a triangulated AF mesh, so the exported sections have the small linear segments inherent in its native topology.

`af-fitting-mesh.json` selects the v6 candidate under `outputs/af-fitting-genital-v6/`. V5 is preserved with `af-fitting-mesh-genital-v5.json`. The accepted chest v2 remains unchanged. Rear cleft and anal preparation remain separate.

## Measured result

- Maximum change from v5: **0.994 mm**.
- Actual mesh centre section versus broad guide: **0.033 mm RMS**, **0.109 mm maximum**, over the reviewed central interval.
- Original hidden skin can intersect the fitting surface, reaching **1.277 mm** along the local outward direction. Full clearance of that detail is deliberately not enforced.
- No new local self-intersections; the 30 original genital intersection pairs remain removed. The 17 existing waist/knee seam contacts remain unchanged.
- All 12,289 vertices and 24,290 ordered triangles retain their identities; UVs, weights, native indices and all 948 point addresses are exact. Point coordinates follow the revised surface.
- Accepted breast positions and normals, butt/rear geometry, fixed collar and lower thigh gap remain exact. Independently recalculated normals and exported OBJ normals agree.
- Nineteen focused tests pass, including broad-curve recovery and rejection of local oscillations as shape drivers.

The comparison plots show actual mesh sections, without graph smoothing: original orange, v5 blue, v6 green. Geometry-derived normals are updated; no normal-map texture is applied to these reviews.

## Reproduce

Run from this repository with the existing Python/SciPy environment and v5 inputs:

```powershell
C:/Python310/python.exe smooth_af_genital_curve.py
C:/Python310/python.exe review_af_fitting_genital.py
C:/Python310/python.exe audit_af_lower_fit.py
C:/Python310/python.exe -m unittest test_af_broad_curve test_af_tight_cover test_af_fitting_genital test_af_fitting_chest test_af_comparison test_reference_surface -q
```

`--no-manifest` generates a trial without changing the selected candidate. Local artifacts include `AF-Fitting-Small-MediumB.obj`, `AF-Fitting.points.json`, `af-fitting-reference.npz`, `af-broad-curve-report.json`, `af-lower-independent-audit.json`, `smooth-curve-guide.npz` and the profile/overview renders. Game-derived artifacts remain outside Git; code, notes and manifests are published.
