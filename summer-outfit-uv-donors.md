# Requested summer, Socialite and Viera skin UV donors

29 November 2026. Read-only native-model investigation for the existing cleaned vanilla / AF fitting meshes. **2B is excluded** from this candidate donor set. The user's earlier wrap-style top was identified as **Summer Sunset Beach Cover-up**, not the Coatee. Neither 2B nor the Coatee is included in these results.

## Inputs and verification

The local game item census identifies:

| Item | Item ID | Set / variant | Model race |
| --- | ---: | --- | --- |
| Lunar Summer Halter | 2982 | 49 / 5 | female Midlander c0201 |
| Lunar Summer Tanga | 3295 | 49 / 5 | female Midlander c0201 |
| Summer Sunset Beach Cover-up | 36833 | 6137 / 1 | female Midlander c0201 |
| Far Eastern Socialite's Dress | 23009 | 6066 / 1 | female Midlander c0201 |
| Far Eastern Socialite's Skirt | 23011 | 6066 / 1 | female Midlander c0201 |
| Viera Chestwrap | 25208 | 581 / 1 | female Viera c1801 |
| Viera Pantalettes | 25210 | 581 / 1 | female Viera c1801 |

All these item masks are 1023 in the census. Models were extracted directly from the installed native game archives into separate outputs, then losslessly decoded by the existing AssetBridge. All seven passed vertex/index stream and metadata round-trip checks. Only body-skin material triangles are used; clothing UVs are excluded. Viera uses `/mt_c1801b0001_a.mtrl`; other inputs use `/mt_c0201b0001_a.mtrl`. Viera stays in its native race-specific geometry, without scaling or altering the working reference.

The Lunar Summer Tanga uses the same set-49 MDL already inspected as Black Summer Tanga: SHA-256 `819a6f39fd1a219c204cb4bed159dcb8600ce4a8c907685498d0d366c2d1531c`. The colour/material variant is different, not the model geometry. This is reuse of known evidence rather than a new independent mesh.

## Do the UVs help when geometry differs?

Yes, within the shared exposed regions tested. Native stock-skin triangle centroids were located in each donor's unfolded UV triangles, without a spatial nearest-point selection or fitting. This yields pairs with exactly the same atlas coordinate whose 3D positions can differ. It does not assume garment-owned skin must be geometrically identical to stock.

| Donor skin | Skin triangles | Shared stock UV samples | Median 3D difference | Maximum 3D difference |
| --- | ---: | ---: | ---: | ---: |
| Lunar Halter | 830 | 624 | <0.001 mm | 8.096 mm |
| Lunar Tanga | 522 | 126 | 1.914 mm | 9.312 mm |
| Sunset Cover-up | 332 | 160 | <0.001 mm | 9.022 mm |
| Socialite Dress | 476 | 358 | <0.001 mm | 5.118 mm |
| Socialite Skirt | 450 | 88 | 1.379 mm | 9.305 mm |
| Viera Chestwrap | 408 | 296 | 1.170 mm | 8.884 mm |
| Viera Pantalettes | 566 | 112 | 1.570 mm | 11.254 mm |

Top comparisons are restricted to stock samples above Y 1100 mm; lower comparisons above Y 810 mm. Sample sets differ with outfit coverage, so the table is not a ranking on identical samples. Many upper-body samples match essentially exactly, but 118 Halter and 50 Sunset shared samples differ by more than 1 mm. These are native-stock comparisons, not a validation of every cleaned cloth-derived vertex or of anatomical placement under hidden areas. Seams and overlaps still need explicit interpretation.

The evidence supports using UV coordinates as correspondence information while preserving the cleaned fitting geometry, rather than copying the donor's shape. Viera's numbers also include its race-specific shape differences.

## Additional UV addresses

The texture atlas already contains the breast artwork. The following percentages concern the availability of native skin-triangle UV addresses, **not missing artwork**:

| Combined sources | AF UV footprint addressed | Top | Legs |
| --- | ---: | ---: | ---: |
| Stock skin + known UV conversion | 90.03% | 93.43% | 86.26% |
| Add Lunar Summer Set | 93.18% | 96.64% | 89.35% |
| Add Summer Sunset Cover-up | 93.51% | 97.27% | 89.35% |
| Add Socialite Dress/Skirt | 94.25% | 97.49% | 90.65% |
| Add Viera Chestwrap/Pantalettes | 95.12% | 97.56% | 92.41% |

Lunar Halter supplies the broadest additional breast skin of these donors; Sunset contributes centre/inner chest evidence. Socialite Skirt and Viera Pantalettes supply hip-region UVs. Viera Chestwrap adds a small further upper-body increment in this combined order, though it also provides useful independent overlapping observations. Contributions overlap and depend on ordering. The masks are raster UV-area estimates at 1024², not percentages of physical surface area or proof of exact registration.

## Outputs and reproduction

`review_outfit_skin_uv_donors.py` writes under `outputs/summer-uv-review/`:

- `requested-donor-uv-texture-overlay.png`: each requested donor's actual skin UVs over the Bibo skin image.
- `requested-skin-uv-coverage.png`: individual and combined address availability; orange denotes absent skin triangles, not absent texture artwork.
- `summer-chest-same-uv-geometry-comparison.png`: stock/donor points at identical UV positions, against the current reference for context.
- `requested-donor-report.json`: native source hashes, coverage, shared-UV sample differences and examples.
- `requested-donor-uv-arrays.npz`: retained native skin triangle coordinates and unfolded UVs.

`tools/ExtractNativeUvSources` extracts explicitly supplied native game paths to a local output folder, records SHA-256 receipts and writes an AssetBridge input manifest. It refuses to overwrite differing existing extracts. The model snapshots and receipts are under `native/`, `decoded/`, `native-extra/`, `decoded-extra/`.

```powershell
C:/Python310/python.exe review_outfit_skin_uv_donors.py
```

Use the established Python/SciPy dependency path. No UV assignment to the current cleaned body, point replacement, body morph, wrap solve or installed-mod changes were performed. The previous wrap-ready files remain intact.

## Separate hybrid mapping candidate

`build_hybrid_uv_map.py` now builds a review candidate under `outputs/hybrid-uv-map-v1/`. It retains all 12,289 AF vertices and 24,290 ordered triangles. Every vertex has an explicit triangle/barycentric address on the cleaned 4x vanilla surface; polygon interiors approximate that surface at AF density. Accepted meshes, existing point sets and the wrap-ready handoff are unchanged.

Native skin UVs supply covered correspondence. For stock skin the native UVs are unfolded **before** interpolation through the saved reconstruction/remesh lineage. Applying the repeat-tile conversion after interpolation was an error in the first diagnostic pass: it generated false UV coverage and chest spikes. Mixed skin/cloth witnesses and long chart-spanning interpolants are excluded. Outfit-only samples bind through the native vanilla control surface and its saved lineage to the cleaned surface; their garment/race-dependent shape therefore remains a source of uncertainty. 2B and the Coatee remain excluded.

For uncovered areas the original saved common-polygon atlas is evaluated directly. Its local grid correspondence receives a harmonic displacement correction fixed to the UV-covered boundary; inferred samples are then bound onto the cleaned vanilla surface. This adapts the previous crotch grid instead of treating its hidden UV islands as shared skin evidence. Two buried genital vertices absent from the historic atlas are explicitly neighbour-filled and recorded. Small gaps use boundary continuation. The crotch estimate is not independently validated anatomy.

Initial joins had 18 collapsed and 28 orientation-screened triangles. A local collar relaxation constrained to the vanilla surface removes the collapsed triangles and leaves one orientation-screen flag at the lower inner-thigh junction. It moves 538 candidate vertices, median 0.97 mm, maximum 10.28 mm; this deliberately relaxes exact UV correspondence locally and is recorded in `joinRelaxedVertex`. No accepted fitting surface is smoothed. The remaining flag, donor joins and large correspondence outliers require review before this becomes a production map. A complete self-intersection certification has not been performed.

On **14,951 identical AF triangle-centre samples** with retained native skin UV witnesses, the distance to the same-UV vanilla location is:

| Candidate | Median | 95th percentile | Maximum |
| --- | ---: | ---: | ---: |
| Historic polygon map, evaluated at AF vertices | 2.978 mm | 10.697 mm | 21.923 mm |
| Shared UV + local grid candidate | 0.321 mm | 0.976 mm | 9.355 mm |

This measures agreement with the shared-UV reference, including finite AF triangle interpolation and local relaxation. It is **not independent anatomical accuracy**, and it does not validate the uncovered crotch. A separate saved-point check has 756 native-skin pairs with AF UV coverage: their previous placement differs from equal-UV placement by median 2.832 mm, p95 11.618 mm, max 23.225 mm. These are different sample cohorts.

The corrected chest shape was also compared to the accepted vanilla geometry with identical cameras and recalculated normals. For candidate chest triangle-centre samples, 95% are within 0.159 mm of the vanilla surface, maximum 0.727 mm. This tests geometric fit, separately from material correspondence. The previous candidate gives p95 0.165 mm, max 0.887 mm on its chest samples; these chest cohorts are selected by position and are not identical.

Outputs include `mapping.npz` (per-vertex vanilla addresses, method/donor labels, pre-repair and final candidates), `AF-on-Vanilla-hybrid.obj`, `test-grid-comparison.png`, `mapping-methods.png`, `chest-surface-check.png`, `accuracy-comparison.npz`, and JSON reports. The 20 mm test grid is defined on AF and carried through each map, so the join behaviour can be compared. Run `test_hybrid_uv_map.py` for lookup and saved surface-address invariants. Existing acceptance manifests and wrap files are not replaced.

## Outlier investigation and symmetry-constrained v2 candidate

**Later correction:** the user's corner-first clarification below supersedes the use of triangle-centre disagreement as a fitting objective. V2 is retained for investigation history; its centre-based scores are not AF corner placement errors.

The user's next request was to trace the remaining errors, inspect the flagged inner-thigh triangle, keep the crotch centreline centred, and use symmetry in estimated areas. `refine_hybrid_uv_map.py` creates an isolated `outputs/hybrid-uv-map-v2/` candidate; `hybrid-uv-mapping-candidate.json` locates its artifacts. V1, both accepted fitting meshes, all original points and the wrap-ready handoff remain unchanged, verified by hashes.

The investigation identified several distinct causes:

- **Outfit-dependent shape bias at donor joins.** V1 mixed stock vertices with outfit vertices at the same atlas addresses but different 3D shapes. V2 measures each donor's offset against overlapping stock skin and harmonically extends that correction across its UV sheet before binding onto the cleaned body.
- **Reliable anchors moved by V1 join relaxation.** For example, AF face 11650's disagreement grew from 0.403 mm before relaxation to 7.081 mm afterward. V2 keeps verified native UV anchors fixed and repairs only untrusted points. The revised disagreement there is about 0.40 mm.
- **Estimated UVs mistaken for native evidence.** 130 stock-labelled vertices bound onto rebuilt patches were reclassified. Another 11 stock fallbacks had no verified retained-skin UV binding. These become estimates instead of hard anchors. The comparison also excludes 213 triangle-centre references based on rebuilt UVs: the earlier 14,951-sample comparison therefore overstated the number of native reference samples.
- **One welded AF vertex can have multiple UV addresses.** V1 selected its largest incident face's address. At the inner thigh, vertex 7711 has approximately (0.505274, 0.552897) and (0.804751, 0.552202), belonging to different adjacent charts. Pinning one representative address does not validate the other. V2 treats 260 such native-labelled multi-chart vertices as local estimates and fits observations from adjoining triangle interiors. It retains the AF vertex and ordered topology.
- **Coverage boundaries cross AF triangle interiors.** Vertex-only lookup missed native observations between corners. V2 adds 1,828 retained-native-UV triangle-centre constraints involving adjustable vertices, while retaining verified vertex anchors.

Face **18201**, vertices 7768/7779/7769, was a real reversal. One native UV anchor and two inferred points became nearly collinear: area 0.645 mm² and minimum altitude 0.095 mm. V2 separates the inferred points along the surface while retaining the anchor. The revised area is 16.826 mm² and minimum altitude 1.953 mm. Orientation screening now finds **zero reversed or collapsed triangles**. This does not constitute a complete self-intersection certificate.

### Centreline and symmetry

Symmetry is applied through a canonical half-space field and mirrored-surface correspondence, rather than assuming every AF vertex has a mirror-index partner. This covers all 3,727 estimated vertices; the subsequent repair also pairs local tangent moves where real mirror vertices exist.

The crotch centreline has a stronger, explicit constraint. Every vertex incident on its AF X=0 cut uses a common lateral scale, selected from the retained native anchor at the rim. All 492 cut endpoints therefore map to X=0, and so do the complete linear segments between them. Binding uses exact intersections of the original vanilla triangles with the requested X plane, so nearest-surface projection cannot reintroduce lateral drift. All 248 incident vertices retain that constraint throughout repair.

V1's centre-trace drift was median 0.191 mm, p95 0.846 mm, maximum **1.404 mm**. V2's maximum is 1.8e-15 mm, numerical zero. The rim anchor also remains unchanged; every verified native UV vertex has zero movement from its original binding.

After rebinding onto the original slightly asymmetric 4x surface, mirrored estimated-surface sample differences are median 0.009 mm, p95 0.057 mm, maximum 0.398 mm. The crotch subset gives median 0.013 mm and p95 0.069 mm. These include target asymmetry and finite AF tessellation/interpolation, and are not a claim of exact global symmetry. The centre trace itself is exactly constrained.

### Corrected comparison and remaining limits

On the **same 14,738 retained native UV reference samples**:

| Candidate | Median | 95th percentile | Maximum | Samples above 3 mm |
| --- | ---: | ---: | ---: | ---: |
| V1 | 0.321 mm | 0.943 mm | 9.355 mm | 97 |
| V2 | 0.307 mm | 0.801 mm | 4.089 mm | 8 |

Representative changes: hip donor seam 7.80 to 0.13 mm; front crotch coverage boundary 7.28 to 0.16 mm; under-seat donor boundary 9.36 to 2.71 mm; armpit donor seam 8.63 to 2.75 mm. The eight remaining >3 mm samples are concentrated at the inner-thigh UV chart junction. They combine conflicting seam guides, inferred neighbouring vertices and finite triangle interpolation. The maximum face, 18187, is 4.089 mm; the interpolation error with all three of its own corner UV addresses evaluated directly would already be about 1.035 mm. The revised map is a continuous compromise rather than proof of exact anatomical alignment at that seam. It remains a review candidate, not a replacement of the accepted wrap inputs.

`review_hybrid_outliers.py` generates the matched-location `outlier-error-map.png` and `inner-thigh-triangle-check.png`; `centreline-check.png` shows actual cut-point lateral displacement. `test-grid-comparison.png` and `mapping-methods.png` retain the full mapping views. Grey areas in the error map have no retained native UV ground truth, not missing skin artwork. `OutlierSamples.csv`, `diagnostics.npz` and `report.json` retain individual samples, classifications, ranked old/new outliers and centre traces. The error maps use unchanged AF geometry to make locations directly comparable.

Five tests in `test_hybrid_uv_map.py` and `test_hybrid_refinement.py` pass, covering chart lookup, measured donor translation removal, exact plane binding (including edges), unchanged AF topology and native anchors, full centre trace, finite/noncollapsed geometry, and replay of every saved vanilla triangle/barycentric address. Reproduce with the established NumPy/SciPy environment:

```powershell
C:/Python310/python.exe refine_hybrid_uv_map.py
C:/Python310/python.exe review_hybrid_outliers.py
C:/Python310/python.exe -m unittest test_hybrid_uv_map test_hybrid_refinement -v
```

## Correct primary criterion: every AF corner's surface correspondence

**Further qualification:** the native trace in the following section shows that AF/vanilla UV compatibility is not exact seam registration. The numerical corner errors below measure adherence to the current UV lookup, not independent anatomical correctness of that lookup. The recorded "conflicts" are cross-layout lookup disagreements, not physical splits in either body.

The user correctly clarified that flat faces do not need to coincide with the curved 4x surface: **the corners must land at their corresponding UV locations**. Earlier 4.09 mm / 9.36 mm figures measured triangle centres. They must not be presented as corner errors, and reducing them is not a valid reason to loosen an exact corner binding. V2 had moved 90 vertices with consistent available native bindings while optimizing that criterion. This was an implementation mistake, corrected in the separate V3 corner-first candidate.

`audit_hybrid_corners.py` evaluates all **72,870 face corners** on the cleaned vanilla 4x reference, using the actual UV of each corner. It no longer chooses one representative incident face to decide whether a shared vertex has a valid correspondence. Rebuilt-patch UVs remain estimates, not original native evidence.

43,386 corners have retained native vanilla UV references. Of these, 42,018 belong to 7,161 vertices whose available target addresses agree within 0.0001 mm. `restore_native_corner_bindings.py` locks those vertices at explicit vanilla triangle/barycentric addresses in `outputs/hybrid-corner-map-v3/`, restoring all 90 loosened vertices. Their referenced corners now have median/p95 error zero, maximum **0.0000906 mm**. The tiny nonzero maximum comes from near-identical available addresses at a shared vertex. These hard bindings are preserved during any subsequent geometric repair.

The audit distinguishes real multi-address conflicts from merely having several UV coordinates. 231 shared vertices have available UV addresses that return different 3D targets under the current lookup. Their target spread is median 0.173 mm, p95 1.777 mm, maximum 4.548 mm; 184 exceed 0.01 mm and 22 exceed 1 mm. For example, AF vertex 726 has three chart addresses whose vanilla targets span 4.548 mm. One welded vertex cannot simultaneously occupy those different XYZs. These are unresolved correspondence/UV-chart consistency cases, not flat-face errors. Conversely, multiple UV coordinates alone are no reason to free an otherwise consistent native binding.

29,484 face corners do not have a retained native vanilla skin UV reference. This count includes donor-guided and locally estimated areas; it is not the earlier UV-footprint area coverage percentage and does not mean missing skin artwork. Their current positions remain on the 4x surface, but that alone does not establish the correct semantic location. The available native corner test must not be conflated with a complete skin-UV atlas on the cleaned smallclothes-derived surface.

All 12,289 V3 vertex surface addresses replay to within 4.7e-13 mm of the original 4x geometry. The protected crotch centre trace remains at X=0 within 1.8e-15 mm. Restoring the exact bindings initially exposed one local reversal; a paired tangent repair moved only unbound vertices 7969/7107 by about 0.098 mm, leaving every locked native binding unchanged. Orientation screening then returned zero reversed/collapsed triangles. Topology, accepted meshes, original point files and the wrap-ready handoff remain unchanged.

New artifacts are `outputs/hybrid-corner-audit-v1/CornerAudit.csv`, `corner-bindings.npz` and `report.json`; V3 adds `mapping.npz`, `AF-on-Vanilla-corner-first.obj` and `report.json` under `outputs/hybrid-corner-map-v3/`. `hybrid-corner-mapping-candidate.json` locates the current corner-first candidate. V1/V2 remain intact for comparison. Two regression tests in `test_corner_bindings.py` verify all available consistent corner constraints, including the 90 restored vertices, the unchanged topology, surface-address replay and centred trace.

```powershell
C:/Python310/python.exe audit_hybrid_corners.py
C:/Python310/python.exe restore_native_corner_bindings.py
C:/Python310/python.exe -m unittest test_corner_bindings -v
```

## Why different UV targets appeared on continuous bodies

The user challenged the seam explanation: a continuous body should not require one vertex to occupy different positions. `trace_uv_target_conflicts.py` traces five representative cases through the original native skin, current flat lineage, raw reconstruction and cleaned 4x surface, and inspects all native UV coordinates at an exact physical seam vertex. It also verifies that the current AF UV arrays are identical to the native AF source snapshots.

The native vanilla seam **does close exactly**. In the shoulder example for AF vertex 726, the three vanilla UV addresses of the same physical point are:

| UV chart occurrence | AF coordinate | Converted native vanilla coordinate at the same native junction |
| --- | --- | --- |
| Main chart | (0.686168015, 0.154738128) | (0.683593750, 0.154907227) |
| Additional chart | (0.756590843, 0.920572102) | (0.756347656, 0.920410156) |
| Third chart | (0.996093750, 0.933593750) | (0.996093750, 0.933593750) |

Using vanilla's own three coordinates returns exactly one XYZ, both on the original native model and the cleaned 4x body: closure spread **0.0 mm**. AF's main chart coordinate differs by about 5.272 horizontal pixels and -0.346 vertical pixels on a 2048² atlas, while its third chart occurrence matches exactly. Applying AF coordinates literally to the vanilla layout therefore samples different places: native target spread **4.559 mm**, cleaned-4x spread **4.548 mm**. Current flat-lineage targets reproduce the original native targets exactly, ruling out the later filtering/remeshing as the origin of this example. Other traced cases already disagree on the original native mesh too: inner thigh about 2.133 mm, arm about 2.263 mm, before reconstruction.

This is evidence of **different UV seam registration between the two layouts**, not a crack in either body and not an intrinsic reason to accept inconsistent geometric targets. The previous explanation was incomplete: merely having UV islands is not the cause. The mapper assumed that texture-compatible UV coordinates were an exact geometric identity across AF and vanilla. The local counterexample disproves that stronger assumption. No claim about the artists' reasons (padding, authoring, etc.) is established by this trace.

The correspondence mapping needs to align corresponding chart boundaries/junctions and propagate that correction within their UV regions before requiring exact AF corner matches. Choosing a chart or averaging inconsistent XYZ targets does not repair that correspondence. Likewise, a numerically exact evaluation of the existing lookup does not prove that its anatomical location is correct. The present candidates remain review artifacts; no new seam correction or accepted-mesh changes were made in this trace.

Results with full native/current face addresses, barycentrics, UVs, XYZs and per-stage differences are under `outputs/uv-target-conflict-trace/trace.json`. Run `trace_uv_target_conflicts.py` with the established NumPy/SciPy environment. Its assertions verify unchanged native AF UVs and availability of the traced native/current target addresses.

## UV boundary registration and rebuilt V4 corner mapping

The user requested correcting the cross-layout boundary alignment and rebuilding the corner mapping. `align_uv_boundaries.py` now registers the correspondence UVs before any corner lookup. **Original AF model UVs, ordered topology, weights, accepted fitting meshes and the wrap-ready handoff remain unchanged.** The new mapping is isolated in `outputs/aligned-corner-map-v4/`; earlier candidates remain intact.

### Boundary correction

Material-chart boundaries are recovered from adjacent physical edges with different corner UVs. Shared junctions and boundary paths provide the pairing structure. Each matched AF boundary interval uses a single normalized path parameter to sample the corresponding native path, driving both UV occurrences together. Three-chart junctions also receive all of the native junction's UV addresses. Closed arm-root paths are included even though their physical start/end vertex is the same: their UV occurrences differ at the arm cut. Unobserved intervals are not extrapolated across clothing holes.

The displacement is continued through each chart by a harmonic UV solve with other chart boundaries fixed. Tiny same-chart UV aliases are given one correspondence coordinate. These operations alter **lookup coordinates**, not the original AF texture coordinates. They do not average different XYZ targets to conceal disagreements. There are zero reversed or collapsed triangles in the corrected AF correspondence UVs.

Stock native boundaries take priority. Registered Lunar/Sunset/Socialite/Viera boundaries extend the observed intervals, including eight donor-only chest-centre vertices. The donor charts are first aligned to stock where available. Donor-to-stock shape correction is then solved on the **physical donor mesh**, with a single displacement at each physical vertex; independent per-UV fits had otherwise reopened material-boundary aliases. Inconsistent stock observations are left unpinned and continued from their physical neighbourhood, rather than averaging their XYZs. Registered donor aliases now return the same point exactly.

249 top and 119 leg boundary vertices receive direct path controls. The largest correspondence-UV displacement is 0.002580 on top and 0.006503 on legs (about 5.28 and 13.32 pixels on a 2048² atlas). 66 top and 6 leg near-identical UV aliases are canonicalized. The shoulder junction's main-chart coordinate now moves to the native junction, rather than sliding to a different place along an otherwise similar-looking curve.

### Corner-first remapping

`audit_hybrid_corners.py` accepts `--uv`, `--mapping` and `--output`, so the corrected UVs can be audited without touching previous artifacts. All 231 previously conflicting native vertices remain referenced and now agree: **zero native shared-vertex target conflicts**. All 1,368 of their previous native corner references are retained, including both/all chart sides; none was removed to obtain the zero count. Their maximum target spread is 4.71e-13 mm. The correction exposes 652 additional native corner references and removes 24 prior hits at other coverage edges.

`remap_aligned_corners.py` re-evaluates every corner with corrected UVs, rebuilds donor guides and continues the local grid from those boundaries. Exact native and internally consistent donor-proxy bindings stay fixed during subsequent operations. Only unbound local estimates receive symmetry continuation and local geometric repairs. No flat-face-centre fitting objective is used.

| Binding source | Vertices | Independently referenced face corners | Maximum error to its lookup target |
| --- | ---: | ---: | ---: |
| Retained native 4x skin | 7,457 | 44,014 | 0.00004545 mm |
| Registered donor proxy | 1,600 | 9,604 | 4.59e-13 mm |
| Local continuation / grid | 3,232 | no independent UV reference | not asserted |

All **9,057 UV-backed vertices are held fixed**. Donor-proxy targets are lower-confidence correspondence estimates for skin absent from the native skin atlas; zero binding error does not establish their independent anatomical accuracy. Corners without their own UV reference can still share a vertex locked by another available corner, and the CSV distinguishes those cases.

The tiny native maximum is a 0.00004545 mm centre-plane precision adjustment at one native rim point. The protected crotch centre trace remains centred within 4.59e-14 mm. Every vertex still has an explicit triangle/barycentric address on the unchanged 4x vanilla surface. The original 231 native target conflicts and the eight donor-only chest-centre target conflicts are all resolved, without averaging their seam XYZ targets.

### Separate geometry review

Holding all UV-backed corner positions fixed leaves **12 facet-orientation screening flags** at native/donor joins near the armpits (faces 673, 675, 3942, 5737, 5884, 5908, 6877, 8625, 8768, 8792, 9425, 9427). None is collapsed. These flags are recorded for separate geometry/correspondence review; they are not shared-vertex UV target disagreements, and the matching corner positions were not loosened to clear the screen. The candidate is not an accepted production wrap or a self-intersection certificate.

Six tests in `test_uv_boundary_alignment.py` pass: one common curve parameter for both UV sides; closure of every original conflict without losing those vertex references; the three-chart shoulder junction; unchanged model UVs and correspondence UV orientation; physically continuous registered donor aliases; and native/donor corner binding plus centreline/surface-address replay. Geometry orientation is reported separately, not claimed to have passed simply because corner correspondence passes.

### Artifacts and reproduction

- `outputs/uv-boundary-alignment-v1/`: `aligned-uv.npz`, `registered-donors.npz`, boundary evidence and registration reports, and `boundary-alignment-comparison.png`.
- `outputs/aligned-corner-audit-v1/`: corrected lookup targets evaluated before replacing the V3 positions.
- `outputs/aligned-corner-map-v4/`: `mapping.npz`, `AF-on-Vanilla-aligned-corners.obj`, `CornerBindings.csv`, `report.json`, and refreshed mapping/test-grid figures. `corner-audit/` independently audits the final positions against the corrected UV lookup.
- `aligned-corner-mapping-candidate.json`: current review candidate and hashes.

The CSV records each original/aligned corner UV, reference class, source, 4x target address, target position and binding error. `native`, `donor_proxy`, `shared_native_vertex`, `shared_donor_vertex` and `local_estimate` remain distinct.

```powershell
C:/Python310/python.exe align_uv_boundaries.py
C:/Python310/python.exe audit_hybrid_corners.py --output outputs/aligned-corner-audit-v1 --mapping outputs/hybrid-corner-map-v3/mapping.npz --uv outputs/uv-boundary-alignment-v1/aligned-uv.npz
C:/Python310/python.exe remap_aligned_corners.py
C:/Python310/python.exe audit_hybrid_corners.py --output outputs/aligned-corner-map-v4/corner-audit --mapping outputs/aligned-corner-map-v4/mapping.npz --uv outputs/uv-boundary-alignment-v1/aligned-uv.npz
C:/Python310/python.exe review_uv_boundary_alignment.py
C:/Python310/python.exe -m unittest test_uv_boundary_alignment -v
```

Use the established NumPy/SciPy environment. Scripts and manifests are published; game-derived meshes, UV arrays and renders remain ignored local outputs.

## Diagnosis of the 12 armpit flags against vanilla 4x

The user's next request was to compare these triangles directly with the vanilla 4x surface and identify their cause. `inspect_armpit_triangles.py` performs a **read-only** audit and writes `outputs/armpit-triangle-audit-v1/`. It does not modify the mapping, the UV registration, the accepted meshes or the wrap handoff; all input hashes are checked.

All 12 flags mix direct native corners and **Lunar Summer Halter donor-proxy** corners. Ten donor vertices participate; eight of them have been placed back inside the already-known native skin domain, and two are on cloth-derived geometry without an independent native skin UV inverse. Every point remains on the 4x surface, so point-to-surface distance alone cannot detect this correspondence error.

For the ten faces whose three final locations are on retained native skin, the audit recovers the **actual vanilla UV** at each saved surface address and compares the signed triangle order with its intended aligned UV. All ten reverse sign. The native corners recover their intended coordinates exactly; the donor corners do not. Their recovered UV positions shift by about **6.95-11.93 pixels** on a 2048² atlas, crossing back over the edge formed by the native corners. This proves a local mapping reversal independently of lighting or a flat triangle's separation from a curved surface.

The two other faces, 3942/6877, each have a cloth-derived corner, so no native skin UV is asserted there. Their facet normals oppose all three actual local 4x surface normals with dot products about -0.99. They also contain one of the donor corners shown to have crossed into native skin. No flagged triangle is collapsed. Faces 5737/8625 are very compressed slivers (minimum altitude about 0.053 mm and about 0.94% of the original AF triangle area); their UV order still proves the reversal despite the more grazing normal-screen result.

Example **face 8768** has native vertices 873 and 482 and donor vertex 1177. The native edge stays fixed. The donor's intended aligned UV is approximately (0.6510867, 0.1753520); its actual 4x location recovers approximately (0.6533290, 0.1699779), on the other side of that edge. The intended signed UV area is -2.1456e-5; the actual recovered area is +6.9360e-6. The native 4x triangles in that region have the original negative UV orientation, so this is not an axis-convention mismatch.

### Cause and correction location

The original cross-layout material-boundary mismatch is resolved. This is a **different interface**: direct native UV lookup versus the donor-only fallback. Native points use the actual 4x skin UV field. Donor points use a coarse registered garment-body sample, nearest projection onto the flat vanilla carrier, then evaluation through that carrier's 4x lineage. That fallback is not constrained to remain on the unobserved side of the native coverage boundary. Its registration/interpolation/projection can therefore bring a donor point back into an already mapped native patch and reverse the order at the join.

The proxy donor triangles involved have only one or two corners supported by stock UV observations; their other geometry is continued through registration. Source tracing shows that several original donor samples already project into native skin. For two mirrored samples, the physical registration changes the projected region from cloth-derived to native skin. Thus the cause is the combined donor-to-vanilla registration/nearest-projection route, not the native surface, not reopened donor UV aliases, and not the flat-face-centre criterion.

The zero **donor binding error** reported earlier means adherence to that estimated proxy target. It does not establish that the proxy chose the correct anatomical position on vanilla. This audit exposes precisely that limitation. The correction belongs in donor-to-vanilla registration / surface UV continuation at the native coverage interface, followed by a new donor corner lookup. It should preserve native corner bindings and the centreline, constrain the continuation to the appropriate side of the native boundary, and maintain local corner order. Averaging seam XYZs or moving correct native corners would hide the bad correspondence rather than repair it.

### Review artifacts

- `corner-order-on-vanilla.png`: face 8768's intended versus actual positions in the vanilla surface UV chart. Shading is retained native UV coverage; the white native edge stays fixed, and the orange donor corner crosses it.
- `armpit-vanilla-comparison.png`: identical right-side corner positions over the actual 4x reference and the mapped AF patch, from front and side. Red overlays include backfaces. Six corresponding flags occur on each side.
- `report.json`: all 12 faces, point addresses, actual surface-normal comparisons, recovered UV order, and the ten donor routes traced back through their source triangles and carrier projection.
- `diagnostics.npz`: exact corner coordinates, reference addresses and UV arrays for reproduction.

Three tests in `test_armpit_diagnostics.py` pass: independent surface-UV order reversal, the donor fallback crossing into native coverage, and unchanged source hashes. Run `inspect_armpit_triangles.py`, then `python -m unittest test_armpit_diagnostics -v`. This turn diagnoses the issue only; no candidate bindings were changed.

## Boundary-conforming donor lookup and regional priorities (V5)

The donor fallback is now rebuilt in `donor_surface_lookup.py` and `remap_donor_corners.py`. `outputs/constrained-donor-map-v5/` is the current mapping review candidate. The accepted AF/vanilla meshes, original model UVs/topology, previous candidates and existing wrap handoff remain unchanged.

### Constraining the lookup rather than moving native corners

The missing part of each registered donor UV domain is clipped against the actual retained vanilla 4x skin UV domain. This inserts the native coverage cut into the donor lookup mesh; interpolating an uncut, coarse donor triangle across that cut caused the V4 error. The clipped domain is triangulated, and a continuous displacement field carries the measured native boundary positions into its donor-only interior. Boundary observations use the vanilla flat carrier through its retained lineage. The existing registered donor supplies the shape prior away from observed boundaries. Entirely unsupported components retain that prior and are explicitly counted in the lookup report; they do not become independent native evidence.

Native-bound AF vertices are excluded from donor selection. Donor samples can project **only onto vanilla faces without retained native skin UV evidence**. There is no unconstrained nearest-surface fallback that could select native skin. A failed UV lookup tries another donor, then the established local-grid route. The lookup omits subpixel polygon fragments below 1e-7 UV area and regularizes polygon-rounding noise at 1e-8 UV distance; no original AF UV data is edited.

Donor UV seam aliases are resolved using the shared registered donor vertex/edge identity and one canonical UV branch. This gives one physical lookup for the same material point. It does not average different XYZ targets. Every supported corner is checked before a donor source can own the shared AF vertex.

### Coverage-based priorities

Top donors compete only with top donors, and leg donors compete only with leg donors. All available donor candidates are evaluated first. Within each anatomical region, priority follows the area of missing AF surface the donor can cover consistently, using the original AF per-vertex area weights. Whole-slot coverage breaks ties. This avoids letting coverage elsewhere on the body dictate a local choice; an unavailable or inconsistent source cannot claim a vertex simply because it occurs first in a fixed list.

Lunar Summer leads the top regions, with Summer Sunset Beach Cover-up, Viera and Socialite filling remaining coverage. Viera leads the leg regions. The selected vertex counts are Lunar top 704, Sunset 273, Viera top 32, Socialite top 10; Viera legs 570 and Lunar legs 11. Detailed regional scores, ranked fallback lists and source counts are saved in `report.json`.

### Validation against vanilla 4x

| Check | V5 result |
| --- | --- |
| Native-bound vertices | 7,457, positions and surface addresses bitwise unchanged |
| Native corner references | 44,014 retained; original maximum 0.00004545 mm precision adjustment unchanged |
| Donor vertices | 1,600; none bound to retained native skin faces |
| Donor corner references | 9,604; maximum shared-target/binding disagreement 6.95e-13 mm |
| Local/grid estimates | 3,232 |
| Original armpit flags | All 12 clear; minimum facet-to-corner 4x smooth-normal dot 0.9875 |
| Whole-mesh orientation/collapse screen | Zero flags |
| Protected crotch centre cut | 492 endpoints; maximum lateral error 4.44e-14 mm |
| Nonadjacent triangle intersections | 12 old pairs removed, no new pairs |

The broader intersection check still reports **341 pairs inherited from V4**, outside the repaired armpit region; this donor correction is not a claim that the whole pre-wrap mesh is intersection-free. Donor continuation remains estimated correspondence in areas with no independent native UV reference. A zero error against the chosen donor target is not an anatomical accuracy measurement.

Only local estimates are continued from the updated donor/native boundary, with the existing symmetry and centre constraints. No native or newly chosen donor target is relaxed to improve flat-face-centre metrics. The new boundary lookup already produces zero orientation flags after this continuation, so no free-join smoothing or tangent untangling is applied to the final candidate.

Eight tests in `test_donor_lookup.py` pass: unchanged native corner/face addresses and references; an adversarial projection into the old wrong native faces rejected by the allowed-face restriction; area-ranked regional priorities within the same body part; independent 4x surface-normal and orientation checks; shared donor alias targets and surface replay; the protected centre cut; no new crossing pairs; and unchanged protected input hashes. The earlier native-boundary/corner and V4 diagnostic regressions also remain passing.

### Artifacts and reproduction

- `outputs/donor-lookup-v1/`: clipped/registered `boundary-donors.npz`, source hashes and per-donor continuation/support report.
- `outputs/constrained-donor-map-v5/`: mapping NPZ, `AF-on-Vanilla-constrained-donors.obj`, full `CornerBindings.csv`, coverage/priorities and validation report.
- `armpit-before-after.png`: identical views of vanilla 4x, V4 and V5; blue native corners fixed, orange donor corners moved to the missing-surface side.
- `test-grid-comparison.png` and `mapping-methods.png`: refreshed chest, pelvis and crotch comparisons.
- `geometry-review.json` and crossing-pair arrays: original armpit face normals and complete before/after nonadjacent crossing evidence.
- `constrained-donor-mapping-candidate.json`: current candidate artifact paths and hashes.

```powershell
$env:PYTHONPATH = ((Resolve-Path '../.work/garment-source/density-python').Path + ';' + (Resolve-Path '../.work/body-map-deps').Path)
$env:OPENBLAS_NUM_THREADS = '1'
C:/Python310/python.exe donor_surface_lookup.py
C:/Python310/python.exe remap_donor_corners.py
C:/Python310/python.exe review_donor_lookup.py
C:/Python310/python.exe -m unittest test_donor_lookup test_uv_boundary_alignment test_armpit_diagnostics test_corner_bindings -v
```

Scripts and notes are published to `refit-tool`; game-derived meshes, arrays and figures remain ignored local outputs.

## Remaining lower-body flags: contact versus penetration

`inspect_lower_intersections.py` independently classifies the 341 remaining **inclusive intersection-screen pairs** in V5. The earlier description of all 341 as intersections was too broad: that screen deliberately includes coincident endpoint and edge contact between triangles with different vertex IDs. This read-only audit leaves the map, native corner positions/addresses, accepted meshes and wrap handoff unchanged and verifies their hashes.

All flags are at existing piece joins: **167 at the right knee, 158 at the left knee, and 16 at the top/leg waist join**. None involves a donor vertex, the crotch, rear cleft or retained internal genital geometry. Of the 196 distinct flagged faces, 194 have three native-bound corners; the two other faces are at the waist and contain a local estimate plus two native corners.

| Geometric classification | Pairs | Meaning |
| --- | --- | --- |
| Point contact | 291 | Triangles meet at an exported join corner with distinct vertex IDs |
| Edge contact | 32 | Triangles meet along their boundaries |
| Interior crossing near the knee join | 14 | Positive intersection extent, with submicron intrusion from the edge |
| Edge entering a face near the knee join | 4 | Likewise a submicron-width seam overlap |

For every flagged pair, the nearest two AF input corners have distinct vertex IDs but are separated by at most **0.00012014 mm** before mapping. The native lookup brings identical UV coordinates to identical vanilla positions: 319 pairs have exactly coincident mapped corners. The other 22 corner pairs differ by at most **0.00036421 mm** after mapping. The native source positions were close rather than exactly welded, so an ID-only adjacency filter does not recognize these geometric neighbours.

The 18 positive-extent overlaps are genuine at mathematical precision, but they are caused by tiny **pre-existing source UV alias differences**, not donor continuation or a broad shape reversal. Their nearest alias UVs differ by at most 2.6656e-7 UV units, or **0.00054592 pixels on a 2048 atlas**. These differences already exist in the accepted AF's original UV data and are unchanged by boundary alignment. Evaluating each exact native UV separately yields very slightly different positions around the knee join. The longest intersection can run along much of a shared seam edge; its length is not its penetration depth. An independent maximum-of-linear-edge-distances calculation bounds intrusion into either face at **0.00014022 mm (0.14022 micrometres)**. Shared interior depth is at most 0.00006926 mm.

The appropriate next implementation change is to make collision diagnostics aware of geometric seam contacts and report tiny alias overlaps separately. This finding does not justify smoothing the body, moving correct native UV corners, changing topology or revisiting the crotch grid. If exact seam identity is later required for an export, canonicalize demonstrated near-duplicate native aliases explicitly, with provenance and a declared precision tolerance, before declaring their bindings fixed; do not silently modify this accepted correspondence during a geometry audit.

`outputs/lower-intersection-audit-v1/report.json` records every pair, original/mapped nearest-corner separation, UV differences, native/donor route counts, topology-component evidence, intersection endpoints and interior depth. `lower-body-flag-locations.png` overlays the flagged whole triangles on the original AF, mapped AF and unchanged vanilla 4x surface. The outlines mark affected triangles, not the submicron penetration area. `lower-intersection-audit.json` records artifact hashes; the V5 candidate manifest links the clarified diagnosis.

Seven tests in `test_lower_intersection_audit.py` pass: synthetic endpoint contact, shared edge contact, proper interior crossing, coplanar area overlap, the actual join/source-neighbour inventory, submicron native-alias overlaps, and unchanged source hashes. Reproduce with the established NumPy/SciPy/Shapely environment:

```powershell
C:/Python310/python.exe inspect_lower_intersections.py
C:/Python310/python.exe -m unittest test_lower_intersection_audit -v
```

## Fixed-corner wrap of the remaining areas

`wrap_remaining_surface.py` wraps the **3,232 remaining estimated vertices** of V5 against the unchanged vanilla 4x surface while keeping all **9,057 native/donor vertices fixed**. Their final positions **and triangle/barycentric addresses are bitwise unchanged**. The inherited local grid already put the estimates on the reference; this final pass refines their placement and joins rather than introducing a different body surface.

The pass uses local scaled as-rigid-as-possible deformation on the original AF connectivity. Local scale is measured only from edges between mapped corners, then extended harmonically into the unknown region. Every trial reprojects only unreferenced vertices to actual vanilla 4x triangles. Source-reflection constraints continue the estimated halves symmetrically; the original common-X constraint on all centre-cut incident vertices prevents crotch wobble. Positive orientation is checked against the actual surface normals at the saved target addresses, with backtracking before a trial is accepted. A final independent nearest-surface orientation screen and complete nonadjacent crossing-pair comparison run after wrapping. No triangle-centre target or smoothing of the accepted AF/vanilla reference is used.

Thirty bounded refinement iterations produce a review candidate in `outputs/fixed-corner-wrap-v1/`. They reduce local deformation energy from 7698.20 to 7361.88; this is a bounded wrap pass, not a claim of an exact global distortion minimum. Median movement of the free vertices is **0.11978 mm**, 95th percentile **0.45982 mm**, and maximum **1.10740 mm**. The complete map remains on the 4x surface. There are **zero orientation/collapse flags**, **no new intersection pairs**, and the 492 protected centre-cut endpoints stay within **4.46e-14 mm** of X=0. The previously accepted negligible knee/waist seam contacts remain unchanged in classification; none is treated as a reason to loosen a mapped corner.

The wrap retains all 12,289 AF vertex IDs, 24,290 ordered triangles and original model UVs. Normals for the exported OBJ and every render are recalculated from the wrapped geometry. Accepted source meshes, V5, donor/native references and the older wrap handoff are untouched; hashes are checked. `fixed-corner-wrap-candidate.json` identifies the current wrapped review candidate without silently replacing source-mesh acceptance.

### Full-mesh review artifacts

- `mapping.npz`: wrapped vertex positions and exact vanilla 4x addresses, with all original mapping/source metadata.
- `AF-on-Vanilla-wrapped.obj`: the complete AF-topology mesh at the vanilla fitting shape.
- `CornerBindings.csv`: updated per-corner reference route and final vanilla addresses; native/donor binding targets unchanged.
- `full-mesh-test-grid.png`: front, back and side of the complete supplied body mesh, using the same 20 mm AF source grid. Cyan marks mapped regions, gold the wrapped small gaps, and purple the wrapped crotch estimates.
- `test-grid-comparison.png`: chest, front/rear pelvis and underside views of original AF, the pre-wrap candidate and the wrapped result, to inspect the joins closely.
- `full-mesh-surface.png` and `mapping-methods.png`: surface-only review and mapping-route context.
- `report.json` and `triangle-crossings.npy`: iteration history, movement and exact-pin checks, centreline and geometry checks.

Five tests in `test_fixed_corner_wrap.py` pass: exact native/donor pins and addresses; actual 4x surface replay with nonzero free-region refinement; independent facet orientation and centred crotch trace; no added intersection pairs; and unchanged protected inputs including the older handoff.

```powershell
$env:PYTHONPATH = ((Resolve-Path '../.work/garment-source/density-python').Path + ';' + (Resolve-Path '../.work/body-map-deps').Path)
$env:OPENBLAS_NUM_THREADS = '1'
C:/Python310/python.exe wrap_remaining_surface.py
C:/Python310/python.exe review_fixed_corner_wrap.py
C:/Python310/python.exe -m unittest test_fixed_corner_wrap -v
```

## Preserved reusable resources — body-correspondence-v1

At the user's request, the current geometry and correspondence are frozen independently of future experiments in **`E:/Projects/FFXIV Dalamud Setup/AF Refit Resources/body-correspondence-v1`**. A second local copy is **`E:/Projects/FFXIV Dalamud Setup/AF Refit Resources/body-correspondence-v1.zip`** (40,401,910 bytes). These assets live outside the ignored working `outputs/` tree and outside the refit-tool Git checkout. `body-resources-v1.json` is the tracked resource index with the bundle-manifest and archive SHA-256 hashes. Preserve this version; subsequent work should create a new version instead of editing the snapshot.

The bundle contains 37 hashed files: cleaned vanilla 4x OBJ/reference; accepted original-shape AF fitting OBJ/reference including its UVs, weights and bone names; the wrapped AF-topology OBJ at vanilla shape; the exact original mapping NPZ and per-corner CSV; a **standalone `correspondence/Body-Correspondence.npz`**; aligned UV and donor evidence; confidence/mapping-route data; previews, reports and seam-contact diagnosis; historical landmarks explicitly labelled as superseded; usage documentation and a frozen tracked source-code ZIP. The source snapshot is commit `e92f63ce99ddbaa35390007df1ff7dd354cfe38d` and includes the preservation/verification script itself.

The standalone NPZ removes dependencies on historical extraction folders when consuming the result. It includes both AF shapes, their shared ordered topology, original and corrected AF UVs, vanilla 4x geometry, actual retained native skin UVs plus their validity mask, the flat carrier, AF-to-vanilla surface addresses, provenance/confidence arrays and opposite AF-vertex-order morph deltas. The confidence classes are native UV 7,457; donor continuation 1,600; wrapped small-gap estimates 1,934; wrapped crotch grid 1,298. It is a reusable **surface correspondence** resource; no baked texture-conversion image or exact native skin UV evidence for the hidden estimated areas is claimed.

`preserve_body_resources.py` refuses to overwrite an existing version. Preservation verified every copied file against its source, checked both morph directions and surface replay, recorded Python/package versions, and verified all archive members and CRCs. A further isolated-Python verification from the parent project folder succeeded using only bundled files, with no access to the historical reconstruction inputs. The original meshes, mapping, old handoff and current working outputs were not modified.

```powershell
C:/Python310/python.exe -I preserve_body_resources.py --verify --destination 'E:/Projects/FFXIV Dalamud Setup/AF Refit Resources/body-correspondence-v1'
```

Game-derived geometry and arrays remain in the local versioned resource directory/archive. The preservation tooling, resource index and these notes are published to `refit-tool` so future work can find and verify the saved baseline.
