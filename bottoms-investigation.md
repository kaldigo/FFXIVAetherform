# Smallclothes and vanilla bottoms comparison

28 November 2026. Native female Midlander bind-pose comparison for the AF fitting reference. The body reference and its 948 landmarks remain unchanged.

Black Summer Tanga is the closer comparison to the standard smallclothes. No.2 Type B Leggings also shares local polygon layouts, but its source geometry has substantially different seat and crotch shaping. Treat those 2B differences as a garment-specific source shape rather than a requirement to reshape the common vanilla reference to match 2B.

## Native models and coverage

The item census identifies Black Summer Tanga as item 6105, set 49, variant 6, material variant 6, IMC mask 1023. Its female Midlander model is `chara/equipment/e0049/model/c0201e0049_dwn.mdl`. The Summer Tanga colours share this model. The source hash matches the independently recorded native-game census: `819a6f39fd1a219c204cb4bed159dcb8600ce4a8c907685498d0d366c2d1531c`.

| Model | Skin triangles | Main briefs triangles used | Additional cloth |
| --- | ---: | ---: | --- |
| Stock smallclothes reference | 474 | 98 plus 8 generated flap-root cap triangles | Previously reviewed flaps and detached details excluded |
| Summer Tanga | 522 | 164 | 184 attribute-tagged auxiliary cloth triangles excluded |
| No.2 Type B Leggings | 400 | 116 | 144 thigh-band triangles and a separate 420-triangle stocking mesh excluded from the central briefs comparison |

The tanga uses `/mt_c0201b0001_a.mtrl` for its skin and `/mt_c0201e0049_dwn_a.mtrl` for the clothing. The main cloth selection is its unconditional first submesh. Its skin mesh includes the legs; the 2B skin mesh ends at the upper thighs above its stockings. Full mesh counts therefore do not establish whether their overlapping pelvic layouts correspond.

2B is item 28712, set 649, variant 1, IMC mask 1023. Its native hash also matches the game census: `270ef5fe16f789bfe478cf9df5c4f894733673bb3fe696ea15cbf7acff1efb13`. The difference is present in the native model, not introduced by an earlier refit. These comparisons use default geometry with no shape replacements or runtime bone transforms applied.

## Shared local topology

The comparison follows geometric connections across skin and cloth material boundaries. It uses the existing cleaned stock reference before density refinement, and native equipment triangles. Coincident positions shared with the target are reserved as fixed correspondence anchors, preventing a topologically regular pattern from sliding onto the wrong row.

| Comparison | Unchanged shared vertices above Y 810 mm | Upper front matched patch | Crotch matched patch |
| --- | ---: | --- | --- |
| Stock to Summer Tanga | 48 | 41 vertices and 48 triangles | 44 vertices and 48 triangles |
| Stock to 2B | 12 at the waist | 14 vertices and 14 triangles | 13 vertices and 12 triangles |

Each patch has an injective vertex assignment, matching edges between all mapped vertices, and matching triangle complexes. Anatomical seeds, the midline, left/right side, a 45 mm displacement bound and the fixed shared-position anchors constrain propagation. The upper-front and crotch maps are independently seeded. Their overlapping vertex assignments do not conflict in these runs; that does not certify a complete combined map.

These are local candidate correspondences, not maximal matches, a proof of common authoring history, or complete body registrations. Propagation flags additional/missing edges, cut transitions and proposed changes that would violate anchors. Such areas require explicit local mapping or common refinement before a fitting morph uses them. Different coverage and additional topology do not by themselves invalidate shared-template fitting.

## Shape differences

Measurements are native millimetres, Y up. At a rear section, more negative Z means farther back. They are direct triangle intersections without texture-normal shading.

| Measurement | Stock | Summer Tanga | 2B |
| --- | ---: | ---: | ---: |
| Lowest main briefs Y | 853.147 | 853.111 | 860.422 |
| Exposed rear skin Z at X 60, Y 860 | -71.761 | -70.628 | -95.822 |

The tanga's lowest crotch point differs from stock by only **0.036 mm**. The 2B point is **7.275 mm higher**. The tanga's exposed rear skin at the sampled section is **1.133 mm forward** of stock, while 2B is **24.061 mm farther back**. All three samples hit actual skin, not underwear. This is a fixed spatial section comparison, not a claim that those ray hits are identical material points.

The crotch topology seed gives another useful local comparison. A stock side vertex at approximately `(17.085, 856.138, 41.616)` mm corresponds in the inspected tanga seed to `(17.619, 855.868, 40.910)` mm. In the 2B seed the side vertex is `(6.690, 862.669, 31.869)` mm. Thus the corresponding seed row is much narrower and higher in 2B. This does not imply one uniform width or displacement for the whole crotch.

The tanga still changes coverage, seam shape and nearby positions. For example, at rear X 40, Y 880, its cloth is around Z -85.797 mm compared with stock cloth at -84.149 mm. These are local garment-envelope differences, much smaller at that sample than the 2B skin difference, and should not be confused with a full naked-body reconstruction.

## Work needed for the AF fitting mesh

1. **Use the stock and tanga observations to establish the common vanilla lower-body reference.** The tanga supports a close local correspondence and comparable overall source shape. Review the remaining seams and split/extra edges explicitly rather than treating every material boundary as a different body region.
2. **Preserve AF body structure through the wrap.** Retain the inner-leg separation, under-seat transition and rear centre structure. Decide how cloth bridges or follows these regions through its classification. A broad underwear envelope does not establish the hidden skin shape beneath it.
3. **Keep observed skin and coverage envelopes identified.** The tanga exposes useful additional skin, but its central front and rear are still covered. It does not by itself establish every hidden anatomical surface.
4. **Map 2B from its actual source shape.** Its raised, narrower crotch and fuller seat are significant source-shape differences. A shared topology map can describe that change, but fitting must not assume it started on the unmodified smallclothes envelope. Existing body and garment weights must be included when validating the conversion.
5. **Review lower-body landmarks after choosing any reference changes.** Add or revise source correspondence only after the source surface and local transitions are agreed. The present inspection does not move the reference, modify accepted landmarks or run a wrap.

The same principle already agreed for the chest applies here: the AF fitting mesh retains its cleavage recess. Cloth spanning a body recess is a separate garment behaviour, not a reason to remove the body feature.

## Reproduce

The 2B inspection:

```powershell
C:/Python310/python.exe investigate_bottoms.py `
  --stock '../.work/uv-stock-lines-20261119/decoded/stock-dwn.json' `
  --bottoms '../.work/resolver-representation-20261118/assets/c0201e0649_dwn.json' `
  --reference outputs/vanilla-reference-v1/vanilla-reference.npz `
  --output outputs/two-b-bottoms-investigation
```

The tanga snapshot was decoded losslessly from the already extracted native MDL using the existing `AssetBridge` in the adjacent plugin checkout. Its local receipt is `outputs/tanga-investigation/decoded/bridge-report.json`. The input MDL is `.work/garment-source/race-audit/mdl/c0201e0049_dwn.mdl` in the shared project root. No game assets are committed to this branch.

With that local snapshot available:

```powershell
C:/Python310/python.exe investigate_tanga.py `
  --reference outputs/vanilla-reference-v1/vanilla-reference.npz `
  --stock '../.work/uv-stock-lines-20261119/decoded/stock-dwn.json' `
  --tanga outputs/tanga-investigation/decoded/c0201e0049_dwn.json `
  --two-b '../.work/resolver-representation-20261118/assets/c0201e0649_dwn.json' `
  --items '../.work/garment-source/race-audit/items.json' `
  --census '../.work/garment-source/census/models.json' `
  --output outputs/tanga-investigation
```

Both output folders contain a numerical report, depth profiles, front/back/side coverage renders, and numbered local-topology comparisons. Body-weight behaviour, animation, physics and a continuous global map remain to be validated.

## 2B normal-reconstructed / filtered-deformation trial

The user's first gear trial uses the **original vanilla No.2 Type B Leggings**, female Midlander model `c0201e0649_dwn.mdl`, item 28712 / set 649 / variant 1. It is not the Watermelon Crushers mod or an earlier refitted mesh. The original MDL SHA-256 is `270ef5fe16f789bfe478cf9df5c4f894733673bb3fe696ea15cbf7acff1efb13`. All three native material meshes are retained: exposed skin, briefs plus thigh bands, and stockings. Outputs are isolated in `outputs/two-b-refit-v1/`; the preserved body resource bundle and previous handoff remain unchanged.

### Reconstruction first

`normal-assets/Program.cs` now accepts an optional asset-spec JSON while retaining its original two-argument body-extraction behaviour. `two-b-normal-assets.json` selects this MDL and its actual skin / a / b materials. Normal textures are identified by sampler ID, decoded and hash-checked through the same native shader-frame conventions as the body. Both gear materials use `v01_c0201e0649_dwn_n.tex`; skin uses the original body normal texture.

`reconstruct_gear_normals.py` generalizes the existing conforming edge-length refinement, per-area AF density calibration, stored MDL normal/binormal frame, and orientation-constrained normal-field integration. The resulting gear has **20,097 vertices and 40,044 triangles**. Measured density is **4.0331x AF Medium B leg density** after reconstruction and **3.9163x** after resizing. This is triangles per physical area, not four times the native gear face count. The source gear topology is refined and deformed, not replaced by AF topology.

The normal solve converges with zero reversed native faces, minimum signed-area ratio 0.3882, and no smoothing/fabric-detail removal. Centroid normal RMS improves from 12.68 to 3.87 degrees; independent held-out sample RMS is 5.26 degrees (area-weighted 5.43). Source cloth UVs and all named bone weights are carried through exact native barycentric lineage. Original material and skin/cloth masks are retained. Reconstructed renders have fresh geometric normals with no second normal-map application.

### Deformation and stocking-top result

The body pair supplies a displacement field at the vanilla-shaped AF topology. `refit_two_b_trial.py` compares the raw field with a cotangent-operator screened field at 18 mm radius. Surface attachments rotate normal offsets and retain original garment-relative detail. Skin constraints continue smoothly onto adjacent cloth through a 20 mm screened correction. The initial direct-UV skin trial exposed eight incompatible crotch aliases and missing/estimated UV regions; these are recorded rather than averaged into a false exact target.

`refine_two_b_rims.py` retains that initial trial as diagnostic history and generates the current **`geometry-raw` / `geometry-filtered`** comparison. Skin geometry now follows the preserved body surface correspondence onto the curved native AF body, using authored-normal interpolation. It is independent of the incompatible 2B crotch UV aliases. The final skin UVs are only a provisional corner-sampled AF candidate; production atlas seam splitting and textured validation remain necessary.

Filtering the cloth field alone cannot remove a wave imposed by the skin attachment at its rim. The current trial therefore filters **the displacement of each stocking-top curve relative to its original curve**, not the original garment shape. Its target is constrained to exact horizontal sections of the curved AF thigh surface, followed by a smooth skin/cloth transition. No plane is imposed on the thigh skin, and no broad smoothing of the reconstructed clothing is performed.

Each original reconstructed stocking-top loop contains 72 vertices. The diagnostic resamples each at 256 equally spaced arc positions and measures its high-frequency height residual using a wrapped Gaussian with sigma 8 samples:

| Stocking top | Reconstructed vanilla | Raw deformation with curved skin | Filtered field plus rim guide |
| --- | ---: | ---: | ---: |
| Left, height ripple RMS | 0.1819 mm | 0.3299 mm | 0.2403 mm |
| Right, height ripple RMS | 0.1825 mm | 0.3294 mm | 0.2395 mm |

The final guide reduces this ripple by about **27% relative to the raw control**, although it does not restore the exact original ripple level. This comparison includes the explicit rim guide as well as field filtering; it is not evidence that field filtering alone fixed the boundary. The original broad rim rise is preserved in the source-plus-displacement construction, while AF's broad thigh shape changes its resulting range. Cross-sections 8 mm above the highest rim point follow the AF guide to about **0.091 mm RMS**, with maximum deviations around **0.409 mm**, from finite fitted facets between surface-bound corners. Skin vertices themselves bind to the curved guide within numerical precision. These measurements support retaining the round thigh section instead of flattening it to a rim plane.

### Limits found by the test

This is an **experimental static geometry trial**, not an accepted or production-ready refit. `audit_two_b_trial.py` finds **32 skin facets opposing the AF surface near the inner crotch**, and **35 inclusive self-intersection pairs**. The opposed triangles originate at source Y 849.7–897.6 mm near the crotch, outside the stocking-top rings at source Y 815.3–829.4 mm. There are zero collapsed triangles. These failures remain recorded and need correction; they are not cleared by the positive reconstruction and cuff tests.

The test confirms that the stocking boundary requires its own coherent attachment constraint. It does not certify the entire garment or prove that all garment types can use the same filter settings. Original weights are retained, but animation/physics and an in-game MDL export have not been validated. Clothing UVs are preserved; the candidate skin UVs still need production seam handling. No source asset, AF fitting mesh, vanilla reference or saved body resource was replaced.

### Review and reproduction

- `reconstruction/`: source attributes, density controls, normal-reconstructed gear NPZ/OBJ, solver and density reports.
- `geometry-filtered.obj` / `.npz`: current rim-guided static trial. `geometry-raw.obj` / `.npz`: its raw-field control.
- `raw-refit` / `filtered-refit`: earlier direct-UV skin experiment, retained solely for diagnosis.
- `stocking-tops-closeup.png`: reconstructed vanilla versus raw and filtered/rim-guided AF fits, from front and rear.
- `reconstruction-and-refit.png`: full gear and cuff comparisons against original vanilla with actual normals.
- `stocking-skin-sections.png`: fitted skin sections over the curved AF target; gold target, mint fitted skin.
- `refit-report.json`, `rim-guide-report.json`, `stocking-rim-review.json`, `reconstruction-and-cuff-audit.json`, `geometry-audit.json` and `trial-intersection-pairs.npy`: source/projection, rim, shape and unresolved-defect evidence.
- `two-b-refit-trial.json`: current trial paths/hashes and explicit status.

Six tests in `test_two_b_trial.py` pass, covering calibrated normal reconstruction, source UV/weight lineage, improved rim ripple on both legs, retained curved sections, explicit recording of remaining crotch defects, and unchanged body inputs/resources. Passing these checks is not a global geometry pass; unresolved faults are stated above.

```powershell
$env:PYTHONPATH = ((Resolve-Path '../.work/garment-source/density-python').Path + ';' + (Resolve-Path '../.work/body-map-deps').Path)
$env:OPENBLAS_NUM_THREADS = '1'
dotnet run --project normal-assets -- 'D:/Games/SquareEnix/FINAL FANTASY XIV - A Realm Reborn/game/sqpack' outputs/two-b-refit-v1/assets two-b-normal-assets.json
C:/Python310/python.exe reconstruct_gear_normals.py --snapshot '../.work/resolver-representation-20261118/assets/c0201e0649_dwn.json' --assets outputs/two-b-refit-v1/assets --output outputs/two-b-refit-v1/reconstruction --factor 4
C:/Python310/python.exe refit_two_b_trial.py
C:/Python310/python.exe refine_two_b_rims.py
C:/Python310/python.exe review_two_b_trial.py
C:/Python310/python.exe audit_two_b_trial.py
C:/Python310/python.exe -m unittest test_two_b_trial -v
```

## V2: protected reconstruction and offset-preserving attachments

The user rejected V1's loss of the stocking-induced skin bulge and the displacement of UV-backed panty openings. The diagnosis confirmed two errors: normal reconstruction moved 96 native skin controls near the stocking tops (up to 4.8310 mm), and the refit replaced the garment-owned skin shape with bare AF skin. A subsequent whole-skin geometric projection discarded valid UV anchors. Original clothing texture UVs were retained, but that alone did not constrain their physical openings. V1 is retained as a failed baseline, not an accepted fit.

`redo_two_b_offsets.py` writes the isolated retry in `outputs/two-b-offset-refit-v2/`. It retains the same 20,097 vertices / 40,044 ordered refined triangles for direct comparison, and leaves V1, accepted body meshes and the preserved body resource bundle unchanged.

### Source shape before resizing

The baseline is reconstructed from the original gear's positions and authored normals using shared curved source patches. Actual material normal maps remain at their original strength and are integrated as geometric relief on this baseline. The source shape is now constrained during the solve: **all 553 native geometric controls** and additional material-contact/cuff-region profile curves are fixed, totalling **1,709 protected reconstruction vertices**. This protects the original compression shape between native row endpoints as well as those endpoints. There is no post-solve smoothing to make a lower ripple score appear favourable.

`integrate_height` now accepts optional exact fixed vertices, eliminates those unknowns from the sparse solves, and zeros them before considering a checkpoint. Default callers retain the open-boundary constraints. Existing body results are not regenerated. Reconstruction is about **3.9525x AF density** on the reconstructed physical area. Preserving the source profiles trades some normal-field agreement for explicit shape constraints: held-out area-weighted angular RMS is 7.08 degrees versus V1's 5.43. The native cuff controls now move **exactly 0 mm**, versus V1 median 1.2469 mm and maximum 4.8310 mm. This is a shape-constrained approximation to the authored normal field, not a claim of pixel-identical game shading.

### Attachments and distances are different data

For each gear vertex the retry records a vanilla attachment, a target AF attachment, a source offset, and the source/target surface normal frames. For valid skin UVs, the vanilla attachment is evaluated in the retained **actual vanilla 4x skin UV field**; the corresponding AF attachment is evaluated through the aligned shared-UV correspondence on the curved AF fitting body. Original world-space offset vectors are rotated into the target frame without changing their full lengths or signed normal components. Skin uses this same offset transport; it is never snapped onto bare AF skin.

**3,111 UV-backed attachments are fixed throughout transfer**, including **78 verified vertices on shared panty-leg-opening edges**. Their final gear positions equal AF attachment plus transported original offset exactly. No rim-plane projection or skin projection runs afterward. The eight incompatible crotch aliases use explicit local estimates, rather than causing the entire skin region to lose UV constraints. Unobserved garment areas use geometric attachment estimates. Only their body-attachment displacement is filtered, with the UV-backed attachment displacement held as a Dirichlet constraint. The offsets themselves are not smoothed; every final vertex is its effective target attachment plus its rotated source offset.

`attachments.npz` retains source/target/effective attachment points, vanilla 4x and AF triangle/barycentric addresses, offset vectors and normals, selected material-corner witnesses, exact UV masks and the eight local-estimate exceptions. Full offset-length preservation over all 20,097 vertices is within 1.1e-13 mm. UV-backed signed normal offsets are preserved within 6e-14 mm, and post-transfer UV-opening drift is **0 mm**. These are attachment/offset invariants; they do not assert exact anatomical correspondence in estimated regions.

The garment's area grows during resizing, so the unchanged refined topology measures about **3.7277x AF density afterward**. The original request's approximately 4x reconstruction is calibrated before resizing. Cloth UVs, original named/interpolated weights and ordered triangle identities remain unchanged. Candidate AF skin UV corner samples still need production seam/texture validation; no animated or in-game export is claimed.

### Comparison and remaining faults

- `stocking-reconstruction-comparison.png`: original vanilla with actual normals, previous reconstruction, and new source-shape-protected reconstruction; front, rear and side under matched diagnostic lighting.
- `offset-refit-comparison.png`: new vanilla reconstruction, V1's projected-skin result, and V2's offset-retaining result. The garment-induced bulge is carried to AF rather than replaced with a plain body section.
- `full-refit-comparison.png`: full front/rear V1 versus V2.
- `2B-AF-offset-refit.obj`, `offset-refit.npz`, `attachments.npz`, `report.json`, `comparison-audit.json`: current static trial, explicit attachment data and validation.
- `two-b-offset-refit-trial.json`: paths/hashes and current review status.

The new reconstruction has **zero collapsed triangles and zero inclusive self-intersections**. The refit has zero collapsed triangles but **36 genuine interior crossing pairs around the inner crotch/front inner-leg region**, with maximum face intrusion about 2.632 mm. These are not negligible seam contacts. They remain visible, recorded faults; the retry is still a review trial. Mapped openings or offsets were not loosened to conceal them. This result demonstrates the corrected preservation/transfer behaviour, not a clean production refit or a claim that every previous failure is resolved.

Eleven checks pass across `test_two_b_offsets` and the existing `test_normal_reconstruction`: optional interior shape pins, normal-frame rotation/identity, native control and profile preservation, fixed UV/opening attachments, full-distance and signed-offset preservation, topology/cloth-UV/weight/source integrity, and existing reconstruction/normal decoding regression checks. Passing these invariants does not clear the independently reported crotch crossings.

```powershell
$env:PYTHONPATH = ((Resolve-Path '../.work/garment-source/density-python').Path + ';' + (Resolve-Path '../.work/body-map-deps').Path)
$env:OPENBLAS_NUM_THREADS = '1'
C:/Python310/python.exe redo_two_b_offsets.py
C:/Python310/python.exe review_two_b_offsets.py
C:/Python310/python.exe -m unittest test_two_b_offsets test_normal_reconstruction -v
```

## V2 diagnosis: reconstruction roughness and annotated red/green failures

The user identified roughness in the source-shape-preserving reconstruction and marked the skin folds beside the briefs in red and the spreading lower opening in green. `diagnose_two_b_v2.py` writes isolated comparisons under `outputs/two-b-v2-diagnosis/`, preserving V2 and every body resource unchanged. These are controls for identifying the error, not an accepted V3 refit.

### Roughness is geometry, not stale normals

Exported normals agree exactly with an independent recalculation. The added normal relief between the hard profile curves introduces the roughness. Those positional constraints keep the broad source shape, but do not enforce smooth derivatives across their neighbourhoods. In the 815–855 mm source cuff-skin band, 402 unpinned vertices have median 0.0673 mm normal-relief displacement, 95th percentile 0.2421 mm and maximum 0.8922 mm. Comparing the same 3,094 cuff edges, the adjacent-facet angle's 95th percentile rises from 12.66 degrees on the authored-curve baseline to 17.64 with relief; its maximum rises from 26.60 to 42.30 degrees. The broad profile can therefore be correct while local slopes become rough. A corrected integration needs derivative/curvature continuity of its residual displacement with the source profiles retained; simply recalculating normals cannot repair this geometry.

### The retained offset was rotated using the wrong evidence

V2 preserved vector lengths but used the minimum rotation between a vanilla geometric normal and an AF curved-surface normal. The two normals are sampled from differently reconstructed surfaces; their difference is not the body morph's local rotation. The resulting independent rotation can move a gear vertex by 11.84 mm, even with its UV attachment unchanged. Filtering the attachment displacement did not filter that rotation. The fixed-attachment and distance checks verified their stated invariants, but did not independently establish that the chosen frame represented the correct deformation.

The diagnostic keeps the exact same effective target attachments and source offsets and changes **only** their rotation. A control obtains rotations from local best-fit transformations of the actual matching vanilla-shaped AF / original AF fitting geometry, continues that field over an 18 mm neighbourhood, and projects interpolated matrices back onto proper rotations. It retains offset lengths. V2 has 36 self-intersection pairs; the unrotated diagnostic control has zero, and the body-derived-rotation control also has zero. The body-derived control removes the pronounced folds/flaring seen in the comparison while keeping UV body-attachment positions fixed. This identifies the frame choice as the source of those faults; it does not fix the independently observed reconstruction roughness or validate final skin textures/animation.

### Green opening: trace rather than assuming missing UVs

The lower-front shared skin/panty curve around the green annotation contains **28 vertices in the traced region: 6 UV-backed and 22 estimated**. Thus most of the *overall* opening being UV-backed does not make the circled bottom fully mapped. More importantly, even the six UV-backed points move incorrectly because the offset rotates around their fixed attachment. Switching only the rotation changes their positions by a median 7.12 mm, up to 10.29 mm.

Concrete example: vertex **307** is UV-backed. Its vanilla X is **14.5620 mm**. The V2 normal-based rotation is **54.8648 degrees**, placing the garment vertex at **X 23.6565 mm**. The actual body-derived rotation is **2.8203 degrees**, placing it at **X 14.7683 mm**, with the **same UV attachment** at `(18.1361, 851.4492, 48.6538)` mm in both controls. Its source offset is `(-3.6636, 8.3280, -10.0944)` mm. The green flare is therefore not evidence that those UV coordinates slid; the wrong rotation points the retained offset outward. The red skin folds are part of the same deformation-field failure.

`circled-crotch-rotation-comparison.png` zooms into the marked region: source reconstruction, V2 and body-derived-rotation control. A white cross marks the identical UV attachment for vertex 307, and an orange dot marks that same garment vertex. `circled-region-trace.json` records the curve counts and exact example. `reconstruction-and-frame-ablations.png` separates the authored baseline, rough normal reconstruction, V2 transfer and corrected-frame control. `ablations.npz`, intersection arrays and `report.json` preserve numerical evidence and input hashes. `two-b-v2-diagnosis.json` indexes the diagnostics.

Three tests in `test_two_b_v2_diagnosis.py` pass: proper orthonormal rotations, offset-length and shared-attachment replay; the independent intersection controls and UV-backed example; and unchanged source hashes plus current exported normals. Reproduce with the established NumPy/SciPy/Pillow/Shapely environment:

```powershell
C:/Python310/python.exe diagnose_two_b_v2.py
C:/Python310/python.exe -m unittest test_two_b_v2_diagnosis -v
```

### Why the earlier panty opening looked steeper

`trace_two_b_panty_slope.py` compares exactly the same front opening material vertices (307 and 11114, both UV-backed), plus a whole-front chord ending at vertex 4586. It writes `panty-edge-slope-trace.json` and `panty-edge-slope-comparison.png` beside the V2 diagnosis. Angles are measured from horizontal in the same orthographic X/Y view; these chords are not claims that the entire curved opening has one constant slope.

For the lower-front chord: reconstructed vanilla is **66.82 degrees**, the earlier projected-skin AF trial **65.48**, V2's incorrect normal-based rotation **70.03**, and the body-rotation control **64.41**. The incorrect rotation pushed vertex 307 outward and down. Correcting it raises that lower point by **4.85 mm** and brings it inward by **8.89 mm**, while the upper comparison point barely changes. This removes artificial steepness and the lower flare. It does not mean the UV attachment slid.

There is also a smaller real change relative to vanilla: the same chord becomes about **2.41 degrees shallower**. The shared-UV body mapping lowers the upper attachment by **11.27 mm** versus **5.73 mm** at the lower one, and moves the upper attachment outward relative to the lower. The resulting chord has 95.14 mm vertical rise over 45.56 mm horizontal run, versus vanilla's 100.64 / 43.09 mm. This is nonuniform body-shape deformation, separate from the wrong-rotation fault. The whole-front chord changes from vanilla 58.57 degrees to 60.63 in the control, so describing the entire panty as uniformly flatter would be inaccurate.

Fixed UV body attachments and retained offset lengths do not mathematically preserve garment edge angles. Exact preservation of a particular edge curve would require an additional garment-shape constraint and a check for compatibility with its attachment constraints. No geometry or attachment was changed during this slope investigation; source hashes are saved and checked. Reproduce with `C:/Python310/python.exe trace_two_b_panty_slope.py` in the established environment.

## V3: body rotation, smoother relief and constrained original edge curvature

`refit_two_b_edge_v3.py` writes a separate review candidate under `outputs/two-b-edge-refit-v3/`. Accepted body resources, V1, V2 and the diagnostic controls remain unchanged. `two-b-edge-refit-trial.json` indexes the new local assets and hashes; game-derived assets remain outside Git.

The reconstruction retains the same authored curved scaffold and all **1,709 source profile vertices**, including all **553 native controls**, exactly. A skin-only scalar-height bending penalty, `64 * L.T * diag(1/mass) * L` in mm units, regularizes the additional normal-map relief during integration. The original material normal field is still sampled; clothing relief is unchanged. This avoids smoothing the mesh envelope or flattening the stocking bulge. The shared integration function accepts this optional regularizer; its default behaviour is unchanged.

The same 402 unpinned cuff vertices now have median added relief **0.0061 mm**, p95 **0.0371 mm**, maximum **0.1008 mm**, versus V2's 0.0673 / 0.2421 / 0.8922 mm. Scalar-height bending energy falls from **104.5564 to 3.0526**. This is a reduction in the reconstructed residual's roughness, not proof of identical shading: the same cuff-edge facet-angle p95 is now **16.39 degrees**, versus V2's 17.64 and the authored scaffold's 12.66. Some scaffold faceting remains visible. Fresh geometric normals are calculated for all reconstructed/refitted comparisons.

Offset transport uses the frozen proper rotations derived from matching body geometry in the V2 diagnostic, rather than independent normal differences. Every vertex retains its source offset length (maximum numerical error **1.1e-13 mm**). The garment skin is not projected onto bare AF. All **3,111 UV-backed body attachments and transported garment targets** remain exact; all **78 UV-backed panty-opening vertices** are bitwise identical to the body-rotation control.

Each closed leg-opening curve has 86 vertices: 39 fixed UV-backed vertices and 47 estimated vertices. A constrained curve solve matches original curvature and tangents rotated by the local body rotation, with one median size ratio per opening (about 1.027), plus a weak proximity term. Original-curvature mismatch falls by approximately **24% on each opening**. Estimated vertices move by at most **3.3701 mm**. A screened 15 mm extension distributes the correction through neighbouring estimated attachment positions, leaving every UV-backed position fixed and transported source offsets intact. The full correction passes the geometry check: **zero reversed/collapsed triangles and zero inclusive self-intersections**.

The lower-front chord between the same two fixed UV vertices remains **64.41 degrees**, compared with vanilla's **66.82 degrees**. Preserving the original curve is a soft objective between hard targets; it cannot restore an incompatible endpoint angle. Neither UV targets nor source offsets were loosened to conceal that limitation.

The reconstructed mesh has **20,097 vertices / 40,044 triangles**, about **3.9541x AF density** before resizing and **3.7440x** afterward as its area grows. Ordered topology, clothing UVs and named/interpolated weights remain unchanged. This is a static review candidate; AF skin UV seam/texture validation and game export remain separate work.

`review_two_b_edge_v3.py` produces matched front/rear/side views in `reconstruction-smoothness-comparison.png` (original with actual normals / V2 / V3), `edge-refit-comparison.png` (new vanilla reconstruction / prior body-rotation control / completed V3), and `edge-constraint-isolation.png` (same V3 before and after edge correction). `panty-edge-closeup.png` marks unchanged UV-backed vertices in cyan. `full-refit-comparison.png` shows full front/rear views. Export: `2B-AF-edge-preserved.obj`; replay and attachment data: `refit.npz` and `attachments.npz`.

All **19 tests pass**, including eight new checks for exact source/profile and UV preservation, smoother skin residual with unchanged cloth relief, identity curve fitting, improved edge curvature, offset replay/topology/weights, no collapses/intersections, and unchanged input hashes. Reproduce in the established dependency environment:

```powershell
C:/Python310/python.exe refit_two_b_edge_v3.py
C:/Python310/python.exe review_two_b_edge_v3.py
C:/Python310/python.exe -m unittest test_two_b_edge_v3 test_two_b_offsets test_normal_reconstruction -v
```

## Separate V3 surface post-process trial

`postprocess_two_b_surface.py` reads the completed V3 trial without modifying it and writes `outputs/two-b-surface-postprocess-v1/`. The reconstructed vanilla gear is the differential-shape reference. With its source cotangent operator `L`, vertex area mass `M`, V3 positions `q`, reconstructed positions `p` and body rotations `R`, the deformation residual is `M^-1 (Lq - R Lp)`. A 12 mm screened low-pass estimates the broad, intended variation in that residual. The candidate suppresses the remaining local variation with a source-relative differential fitting objective and a 5 mm positional-fidelity scale. This is an approximate smoothness guide under nonuniform stretch, not an exact reconstruction of an independently known ideal AF surface.

All **3,111 UV-backed vertices**, both entire panty-opening curves, all **1,709 native/profile control vertices**, open boundaries and shared material boundaries (including the stocking rims) are hard positional constraints: **3,883 protected vertices total, 0 mm movement**. Thus the stocking bulge's native/profile controls remain exact. Free vertices can move between those controls; the entire interpolated bulge surface is not claimed to be frozen. The pass preserves ordered topology, UVs, named weights and source inputs. It recalculates geometric normals.

The full correction passed the geometry check without reduction: **zero reversed/collapsed triangles and zero inclusive self-intersections**. The source-relative local curvature residual energy drops from **276.5225 to 193.8551**, approximately **29.9%**. This is the trial's own objective, rather than an independent perceptual quality score. Movement over all 20,097 vertices is median **0.0106 mm**, p95 **0.1212 mm**, maximum **1.2724 mm**. Among 16,214 free vertices, median is **0.0135 mm** and p95 **0.1520 mm**. The visual change is subtle; remaining source faceting and unevenness forced by hard constraints are not declared solved.

Unlike V3's original offset transport, the post-process permits free surface positions to change, so their original offset lengths are no longer an exact invariant. Original V3 attachment data stays immutable, and protected UV garment positions and their attachment targets stay unchanged. The correction is saved explicitly in `postprocess.npz` together with the protected mask, per-vertex movement and curvature residual fields; `refit.npz` stores the complete new trial and `2B-AF-surface-postprocessed.obj` is its mesh export. `two-b-surface-postprocess-trial.json` indexes local artifacts and hashes.

`before-after-movement.png` shows matched front/rear/side views with freshly computed geometric normals. Its third column is an unlit barycentrically interpolated displacement map on a fixed **0–2 mm** scale. The previous V3 candidate remains the working comparison, and this post-process is a separate review trial.

Six new tests pass: exact protection masks and feature controls; topology/UV/weight and displacement replay; bounded movement and improved residual; identity/rigid-motion zero correction; independent collapse/reversal/intersection checks; and unchanged V3/body resource hashes. Reproduce in the established dependency environment:

```powershell
C:/Python310/python.exe postprocess_two_b_surface.py
C:/Python310/python.exe -m unittest test_two_b_surface_postprocess -v
```

## Garment-independent pipeline regression

The shared pipeline in `run_garment_pipeline.py` now replaces the experimental 2B assumptions with explicit inputs and feature analysis. Its 2B config is data only. A fresh native-mesh run is stored in `outputs/garment-generic-2b-v2/`; the original V3 and its post-process remain unchanged and their artifact hashes are checked. The earlier `outputs/garment-generic-2b-v1/` was a staged integration control. Intermediate `two-b-generic-*` outputs are development controls rather than replacements for either reference.

Automatic analysis identifies **nine feature curves**: both skin/brief openings, both skin/band contacts, both band/stocking contacts and the three open boundaries. There is no expected count in the solver. Skin and cloth roles come from their shader metadata, with no material-index rule. Geodesic contact-profile protection plus skin sharp features identifies **2,609 reconstruction profile/native vertices**, including every one of the old **1,709** protected points. The old points' reconstructed coordinates remain **exactly unchanged**. All **553 original native controls** are preserved; the new analysis includes additional nearby profiles instead of the prior fixed-height zone.

During development, pinning every sharp cloth edge changed normal relief by up to 6 mm. That control was rejected: cloth geometric sharpness alone now records a candidate feature without forcing all its subdivided edge points onto the baseline. Skin compression and explicitly classified rigid creases receive hard profile protection. This is a general semantic distinction rather than a 2B vertex exception.

The independent density stage reproduces **20,097 vertices / 40,044 triangles**, with a **0.327%** calibration error relative to the requested 4x density. Binding regenerated from the normalized body atlas recovers the same **3,111 UV-backed vertices** and the same **eight conflicting corner-alias vertices** as before, without storing those IDs in the pipeline. UV source anchors agree within **2.6e-15 mm**, and UV target anchors are **exactly identical**. Proper rotations are recomputed from the matching body geometry. Native UV convention and body regions are explicit resource/configuration data.

The edge fitter processes all detected chains, not only the two panty loops. The final post-process protects **4,191 vertices**, including UV-backed points, detected boundaries and profile controls. Protected movement is **0 mm**. Its local curvature residual decreases from **276.7362 to 210.8896** (about **23.8%**); median surface movement is **0.0106 mm**, p95 **0.0973 mm**, maximum **1.2748 mm**. More features are protected than in the earlier post-process, so an identical residual reduction is not expected.

Compared with the saved post-processed 2B reference, whole-mesh point differences are median **0.000107 mm**, p95 **0.2814 mm**, maximum **1.2932 mm**. On skin vertices specifically, median is **0.0364 mm**, p95 **0.7045 mm**. These differences include additional profile protection and newly constrained boundary fitting, rather than lost UV target attachments. Matched front/rear/side renders in `review/reference-comparison.png` preserve the broad shape and stocking compression; the unlit third column shows differences on a fixed 0–2 mm scale. The new reconstruction, refit and post-process all have zero inclusive self-intersections and zero collapsed triangles. The fitting and post-process line searches accept the full corrections without triangle reversals.

The new tests cover arbitrary material IDs, orientation/translation independence, open and closed curves, branch coverage, unknown-role reporting, ambiguous UV-target rejection, rigid/identity transforms and rejection of mismatched mesh lineage. Regression tests verify original profile and opening coverage, rebuilt UV bindings, frozen reference artifact hashes, unchanged topology/weights/clothing UVs, bounded shape differences and independent geometric checks for each new stage. Forty checks pass across the new suites and the prior reconstruction/2B suites; `garment-independent-trial.json` records outputs, hashes and validation. No second real outfit or production animation/game export is claimed by this regression.

The analysis output is intentionally per outfit. It can carry reviewed labels and additional protections for clothing edges the automatic detector cannot identify, such as a painted boundary within one material. The solver consumes those records uniformly. Full interface and reproduction instructions are in the README's shared garment pipeline section.

## Original ten-piece set: shape-first review

The historical set was recovered from `../.work/morph-ten-review-20261120/manifest.json` and the related classified/layer-clearance review documents in the main AF checkout. All ten original female Midlander LOD0 source models were decoded with their actual native normal-map materials and run through the shared pipeline. The target here is the **current AF Small chest / Medium B legs fitting mesh**, with Hip Dips and Soft Butt off. The old ten-piece solver review used Medium chest, so these images compare vanilla with the current target rather than claiming exact replay of that older target.

The user explicitly requested shape review ahead of eventual constraint completion. `review_garment_batch.py` therefore saves bounded full proposals as `shape_preview_only`, keeps `geometryAccepted=false`, records local triangle orientation changes and defers exhaustive self-intersection auditing. The strict production guard remains unchanged. This mode runs reconstruction, binding, edge fitting and the surface post-process; it does not hide proposed shapes behind a geometry rejection, and it does not declare them custom-fit-ready. Native and reconstructed vanilla are shown separately so reconstruction changes can be distinguished from morph changes.

All ten have complete front/rear/side images and OBJ/NPZ outputs in `outputs/ten-piece-generic-v2/`. `index.html` contains per-piece observations and full comparisons; `contact-sheet-1.png` and `contact-sheet-2.png` compare native vanilla with the AF proposals. Teal is skin, other colors distinguish garment materials. Native columns use the actual normal map; reconstructed/refitted columns use fresh geometry normals. Fine material shading and alpha textures are not the final in-game result. `ten-piece-shape-review.json` records the configurations, source and output hashes and local resource paths.

| Piece | Refined triangles | UV-backed vertices | Principal visual observation |
| --- | ---: | ---: | --- |
| No.2 Type B Leggings | 40,044 | 3,111 | Established stocking compression and panty cut retained; comparison control. |
| Ao Dai | 399,060 | 3,360 | Broad cut and pleated hem recognizable; AF transfer introduces horizontal skirt shaping bands. |
| Hesychast's Cyclas | 220,776 | 11,292 | Asymmetric hanging panels and torso cut recognizable; fine relief softer in reconstruction. |
| Lunar Envoy's Trousers of Fending | 165,708 | 752 | Broad leg shape retained; crisp panel definition rounds during reconstruction. |
| Etoile Longcoat | 246,004 | 14,206 | Bodice/bow retained; AF skirt develops horizontal bands and local bends. |
| Scorpion Harness | 122,212 | 5,742 | Harness and shoulder/side-plate arrangement retained; hard edge detail softens in reconstruction. |
| Augmented Credendum Cuirass of Maiming | 441,632 | 725 | Broad armour silhouette retained; rigid detail softens and long rear cloth acquires AF transfer bands. |
| Cotton Smalls / shared Valerian model | 44,240 | 15,724 | Broad shorts cut, openings and exposed leg shape remain coherent in this preview. |
| Mistwake Kecks of Aiming | 61,638 | 0 | Broad trouser cut carried through; fully clothed, so not a skin-UV binding test. |
| Holy Rainbow Coatee | 132,228 | 9,213 | Bodice, puff sleeves, neckline and rose recognizable; small attachment/edge relationships need later constraints. |

These observations identify three useful constraint areas: preserving flat/rigid plate character; coherent deformation of long loose panels; and maintaining attachment/layer relationships. Fine normal-map texture is also softer in geometry-only reconstruction at this density and should not be confused with the additional broad bands introduced by fitting. No per-item shape correction was added to conceal these results.

The initial batch exposed a source reconstruction issue on double-sided and layered cloth: position-only welding combined opposing authored or geometric normal domains, yielding zero displacement directions or zero exported normals. `garment_topology.py` now separates opposing orientation sheets and uses native barycentric lineage to recover control IDs, rather than nearest-position lookup that collapses coincident controls. It preserves ordinary compatible shared surfaces and leaves the established 2B topology/reference unchanged. This is a general source-domain correction, not a complete physical seam classifier. Initial failure diagnostics remain in `outputs/ten-piece-generic-v1/`.

`audit_garment_batch.py` verifies all ten saved proposals: finite positions; no collapsed triangles at the recorded threshold; exact reconstruction profile positions; exact UV-backed refit positions; exact post-process protections; unchanged ordered triangles, source lineage, named weights and bone names; and unchanged cloth UVs. Those preservation checks are distinct from the deferred collision audit and the recorded orientation changes. The original 2B resource hashes also remain verified. The batch's worker-attempt times are not full-run benchmarks because Ao Dai and Cyclas resumed completed preparation/reconstruction/binding, and some density calibrations were reused. Credendum's complete attempt was about 320 seconds; its 441,632 triangles explain why the 40,044-triangle 2B benchmark cannot be generalized to every outfit.

The review scripts include tests for preview non-acceptance, movement bounds, deferred-audit labeling, guard restoration on exceptions, exact raster output with tighter pixel-center bounds, opposing-sheet normal preservation, ordinary alias preservation and coincident native control lookup. All prior body/2B tests are retained. `surface_diagnostics.raster` keeps its previous behavior by default; the opt-in tighter bounds accelerate dense preview rendering without dropping covered pixel centers.
