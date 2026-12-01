# Aetherform Refit Tool

Working area for custom refit authoring using paired AF body surfaces, garment retopology and constrained deformation.

Generated Penumbra mods now use the shared [Sizes/Options format](penumbra-mod-format.md),
with `[AL]` on selectable instruction/custom-fit choices. Plugin deployment remains held.

## Solver routing

The agreed policy is recorded in `refit-runtime-strategy.json`. Runtime requests
without usable source analysis use the existing solver. Usable analysis selects
the new solver at 1x; 2x and 4x are explicit custom-authoring densities.
`run_refit.py` is the headless job entry point, and `refit_routing.py` validates
analysis and selects the route. Runtime requests cannot opt into 2x/4x.

Analysis is published as a versioned bundle with the source-model SHA-256,
compiled operations, facts, relationships, native lineage and cloth-part roles.
The bundle seals its consumed inputs and outputs. Missing, stale, incompatible,
changed or incomplete analysis selects the existing solver. A legacy
classification JSON alone is not a new-system construction bundle.

The headless dispatcher now executes analyzed runtime jobs at 1x and emits native
MDLs. The writer retains native submesh identities, masks, shapes and source
attribute domains, with explicit LOD0-only output. It reuses the established
`BodyMotionTransfer` converter at the new fit's native corners, then transfers
converted weights by exact source lineage, sharing packed weights at contacts.
Native read-back checks geometry, weights and submesh masks. Unsupported body
layouts or export failures fall back to the existing solver.
Custom jobs can run the current analyzed pipeline and return high/reduced
interchange candidates, with experimental movement conversion attempted by default.
These jobs do not claim a deployable game-model result. A job may explicitly set
`convertMovement: false` for static authoring, as used by the routing smoke test.
The installed plugin has not been changed. `build_runtime_plugin.py` builds an
isolated plugin overlay with analysis-aware routing and cache invalidation for
solver, mapping, backend and analysis revisions. Registration snapshots are frozen
per worker; cancellation kills the helper process tree and successful/failed jobs
remove their large intermediates. The generated development registration uses
this workspace's Python dependencies and analysis inputs; it is not a portable
release package. Missing registration uses the established solver.

The existing solver's updated mapping resources are baked from the accepted
AF-in-vanilla/AF matched meshes by `bake_runtime_correspondence.py`: AFW2 morph,
AFS1 size bindings and AFM1 skin/cut reference. The morph retains the original
vanilla-derived rest topology (14,420 vertices / 28,746 triangles), resampling
the improved paired-surface deformation while preserving reference offsets.
Its target is vanilla topology in AF shape. The separate skin/cut lookup uses
the paired AF topology in vanilla shape. Base size presets reuse native AF
occurrence correspondence and inherit the accepted Small/Medium fitting cleanup.
The eight base size combinations pass C# morph replay and skin UV/topology checks;
other toggles and modded body variants still need their own validation.

The isolated `tools/runtime-legacy/Legacy.csproj` compiles the sibling AF
checkout's existing solver against those resources. It leaves that checkout's
source files unchanged. This is a local build adapter, not a portable plugin
distribution. `tools/runtime-bridge` invokes its native solver and writes a
separate output only after the solver's read-back checks and input-hash checks.

```powershell
C:/Python310/python.exe bake_runtime_correspondence.py --output <new-map-folder>
dotnet build tools/runtime-legacy/Legacy.csproj
dotnet build tools/runtime-bridge/Bridge.csproj
C:/Python310/python.exe run_refit.py bundle-analysis --config <pipeline-config.json> --output <analysis-bundle.json>
C:/Python310/python.exe run_refit.py plan <request.json>
C:/Python310/python.exe run_refit.py run <request.json>
C:/Python310/python.exe -m unittest test_refit_routing -v
C:/Python310/python.exe build_runtime_plugin.py --output <new-isolated-plugin-folder>
```

Run from this checkout with the established Python dependency paths. Choose a
new bake/job output directory; outputs and analysis bundles are immutable.
Example requests and verification evidence are under `outputs/refit-routing-v1`;
the tracked strategy index records their paths and hashes. Requests contain
`schema: 1`, `model`, `source`, `mode`, `output`, optional `analysis` and `density`,
plus `legacy` settings and the existing `pipeline` configuration. Legacy settings
supply `library`, `originals`, `targets`, `slot`, body options and optional racial
deformer/skeleton files. Job outputs are never installed into the live game.

## Saved static refit stage

The user accepted saving the current static refit stage on 30 November 2026.
`static-refit-stage.json` indexes the versioned checkpoint at
`../AF Refit Resources/static-refit-stage-v1`. It freezes the source checkout,
all ten retained gear references/fits with their individual run provenance,
bindings, analysis, construction policies, body-correspondence resources and
review renders. Every copied resource has a verified SHA-256 hash. Four fits
have the latest contact-contour rerun; the other six retain the earlier full-set
baseline. They are not represented as a fresh ten-outfit run.

The minor resting Cotton overlap is left unchanged. Pose-induced crotch
reversals are recorded for later movement work and are excluded from current
static-shape acceptance. Geometry and weights remain unchanged. The marked
front seam is original normal-map detail. Future work starts from this
checkpoint; deferred work is not reopened automatically. The next stage's
scope is to be supplied by the user.

## AF-density reduction

The next stage reduces the completed garment fit to approximately AF surface
density. `garment_simplification.py` is the garment-independent reducer;
`reduce_fitted_garments.py` runs it on the saved static-stage resources. Outputs
are separate candidates under `outputs/af-density-reduction-v5`; the complete
normal-mapped high/reduced/wireframe gallery is its `index.html`.

The original garment geometry is used explicitly. Native corner identities,
analyzed construction curves, original UV seams and classified skin/rigid
profile edges are lifted through the saved face/barycentric lineage. Their
added samples are protected as well. Open rims, sharp fitted features and
skin/clothing contact curves are retained. Ordinary interior triangulation
edges can be removed. The final audit finds zero lost protected segments out
of 67,059 across the ten pieces.

Reduction uses the pinned MIT-licensed meshoptimizer 1.3.0 JavaScript/WebAssembly
attribute-aware simplifier. It returns a subset of the original fitted vertices,
with no position or attribute update. Separate UV, material, part and orientation
domains remain separate. Full source weights and both final/source-shading UVs
are copied exactly at retained samples. Normals are recalculated across UV copies
while keeping the source sheet domains. Original normal maps remain shading
data; they are not baked back into the mesh. The simplifier retains existing
flagged return triangles unchanged. Local dense rings are protected if measured
shape error exceeds 1 mm or a new smooth-normal orientation flag appears.

All ten reduced candidates pass those sampled checks and reach within 1% of
the selected AF region's triangles per fitted square millimetre. The set falls
from 1,873,542 to 468,808 triangles, approximately 75% fewer. Sampled 95th
percentile high-to-reduced distances range from 0.128 to 0.473 mm; the largest
sampled distance is below 1 mm. This is sampled geometric validation, not an
exhaustive Hausdorff or self-collision certificate. The high-resolution inputs
include the static checkpoint's explicit four-latest/six-earlier provenance.

Each output includes `mesh.npz`, `AF-density.obj`, `movement-targets.npz`, its
report and before/after renders. The NPZ retains source corner addresses and
high-resolution vertex IDs. Movement targets contain the existing exact AF
body face/barycentric anchors, AF weights and bone names. They are a guide for
the later vanilla-to-AF movement conversion; the gear's movement data is not
converted or adjusted in this stage. The preserved high-resolution checkpoint
and previously deferred work remain unchanged. The current suite passes 108
tests, including new original-line, attribute-domain and AF-target invariants.

Setup and reproduction from this checkout (with the existing Python dependencies):

```powershell
npm ci --prefix tools/density-reduction --ignore-scripts --no-audit --no-fund
C:/Python310/python.exe reduce_fitted_garments.py --output outputs/<new-version> --initialize
C:/Python310/python.exe reduce_fitted_garments.py --output outputs/<new-version>
C:/Python310/python.exe render_density_reduction.py --output outputs/<new-version>
C:/Python310/python.exe render_density_reduction.py --output outputs/<new-version> --gallery
C:/Python310/python.exe audit_density_reduction.py --output outputs/<new-version>
```

The saved candidate bundle is `../AF Refit Resources/af-density-refits-v1`,
indexed by `af-density-reduction-review.json`. It includes the ten reduced
OBJs/NPZs, separate AF movement targets, review images and source archive.
`save_density_resources.py` creates a new version and verifies the original
high-resolution checkpoint and all copied hashes. High-resolution analysis
included as provenance keeps its original IDs; use the saved retained-vertex
and corner-address maps when transferring its classifications to reduced faces.

The reducer API accepts source/reference, fitted mesh, analysis, attachments and
AF body inputs directly; it contains no outfit IDs or anatomy masks. The batch
driver is a convenience for the saved ten-piece checkpoint. Meshoptimizer's
[attribute-aware simplification API](https://github.com/zeux/meshoptimizer/tree/master/js#simplifier)
supplies the locked-vertex and attribute-domain functionality.

General garment reconstruction now defaults to **neutral texture-normal input**:
authored geometry normals drive the curved surface, while the original material
normal maps remain available for final shading. Configuration may explicitly use
`reconstructionNormalInput: "full"` (or `garment_pipeline.py reconstruct
--normal-input full`) to replay the preceding texture-baked method. This changes
the garment reconstruction default, not the saved static body references.

The [AF fitting chest preparation](af-fitting-chest.md) starts the Small / Medium B fitting copy by continuing breast curvature through the nipple region. The user-accepted v2 breast revision is retained in [af-fitting-mesh-chest-v2.json](af-fitting-mesh-chest-v2.json).

The [genital fitting-envelope pass](af-fitting-genital.md) unfolds connected inward detail while keeping all AF vertex/face identities, UVs, weights and point addresses. The accepted [broad-curve revision](af-fitting-broad-curve.md) replaces the remaining shelves with gradual curvature through the fitting region, allowing hidden original skin to clip. It retains the removal of 30 original local self-intersection pairs. [af-fitting-mesh.json](af-fitting-mesh.json) identifies the accepted combined fitting mesh: breast v2, genital v6 and [gradual rear turn v3](af-fitting-rear-cleft.md). The rear-to-under curve follows AF's surrounding slopes, with the upper cleft and front preserved. `review_af_fitting_body.py` renders the full selected body and front-to-rear junction views.

The user-accepted **4x working body** is snapshotted under `outputs/working-body-4x/`, with artifact hashes and matching point files recorded in [working-mesh.json](working-mesh.json). Post-processing trials use separate outputs. The [local bra seam/cleavage investigation](bra-postprocessing-notes.md) implements the proposed surrounding-angle approach without replacing that accepted snapshot.

The [controlled pose and animation review](body-motion-notes.md) tests the local bra candidate on the actual vanilla skeleton over 15 procedural clips. The edited chest passes the sampled crossing/fold/collapse checks. Deep bends reveal lower-body issues shared with the raw reconstruction; native game animation and live physics playback remain untested.

The [original-vanilla motion comparison](native-motion-comparison.md) separates existing pose contacts from density-dependent deformation. Flat subdivision alone changes knee positions by up to 30.75 mm relative to the posed original surface. Two source-surface carry trials are diagnostic experiments; neither is adopted as a complete fix.

The vanilla reference is static and used for fitting. Those motion studies are historical explorations, rather than acceptance requirements for this reference. Movement belongs to the AF body and final gear using their own movement data.

## Repository and publishing

- Repository: https://github.com/kaldigo/FFXIVAetherform
- Publish implementation work to branch: `refit-tool`.
- Existing plugin checkout: `../FFXIVAetherform`. This work uses its own checkout here.
- Start with a fresh branch containing only these notes, with no inherited AF source files or history. Develop the refit tool here.

## Agreed approach

1. Preserve AF body topology and vertex identities while morphing a reference copy to the vanilla source shape.
2. Reconstruct the garment in its original shape against that reference, designing topology and deformation constraints together.
3. Bind garment vertices and supporting regions to the vanilla-shaped AF reference, retaining garment offsets and attachment relationships.
4. Apply the paired AF body morph to produce the target fit, with classifications constraining each region's response.

Well-aligned topology gives constraints suitable regions and degrees of freedom. Place edges along intended bends, plate boundaries, garment seams and important bone-weight transitions. Garment topology should suit the body deformation without requiring identical body and garment connectivity.

## Shape and deformation constraints

The AF fitting mesh must retain the central cleavage recess. Clothing that spans it is handled by garment constraints; the body reference is not flattened to match a bra envelope.

The lower fitting surface is intended to be a smooth contact surface comparable to the inner face of panties, prepared on an AF working copy. The [AF base comparison](af-base-comparison.md) supports Small chest and Medium B legs with Hip Dips and Soft Butt off as the working base. Small and XS are effectively tied by surface proximity; Small has the slightly better current paired-landmark score. The comparison identifies the seat, rear centre, underbody and chest as priority regions. No smoothing or wrap has been applied yet, and 2B fitting remains deferred.

Use the base mesh, mesh normals and decoded normal-map information as shape evidence. Combine this with material, connectivity, skinning and author-defined behaviour. Normals inform shape; classifications define permitted deformation.

- Rigid plates and attached gems: preserve dimensions and shape while following their supporting region by translation and rotation.
- Curved armour shells: preserve intended curvature and sharp boundaries.
- Flexible cloth: allow smooth bending with enough geometry for body curvature and articulation.
- Directional details such as flowers: allow bending in specified directions while protecting the profile and attachment offset.
- Seams, openings, thickness and layered attachments: retain their construction relationships.

Simplification must preserve both surface shape and deformation. A flat area may still need vertices where bone influences change. Preserve intended movement and physics, transfer weights deliberately, and respect each model's supported influence count.

## Initial evidence

On 27 November 2026, the user reported trying this method on their current refit with promising results. The garment, assets and exact steps are to be captured from that experiment; no measured outcome has been recorded here yet.

## Proposed gear reconstruction workflow

Recorded on 27 November 2026 as an idea for later work. Do not implement this stage yet.

1. Take the original piece of gear and increase its mesh density to twice or four times the density ultimately required.
2. Use the gear's normal map to reconstruct actual surface geometry on that denser mesh, rather than merely splitting flat faces.
3. Use the reconstructed high density surface as the reference for creating new garment topology at the body's required density.
4. Transfer the gear's normals and UVs onto the new topology.
5. Use this rebuilt, attributed garment as the starting piece for the body morph and subsequent constrained fitting.

The deliberately denser intermediate surface separates shape reconstruction from the final topology layout. The existing bone-weight and physics requirements still apply when preparing the starting mesh. The exact meaning of twice or four times density and the transfer method remain implementation choices for later review.

## Next work

- Capture the current successful experiment, including garment, source body, AF target and authoring steps.
- Establish the paired body references and verify their correspondence.
- Compare original and rebuilt garments in the unchanged source shape before applying the target morph.
- Evaluate constraints, silhouette, contacts, folding and intersections across intended AF presets.
- Validate animation and physics, including bone-weight transitions and rigid attachments.
- Prepare reusable meshes, bindings and constraints offline; measure runtime costs before deciding what belongs in automatic refits.

## Vanilla body reference prototype

The [protected crotch trial](crotch-protection-notes.md) restores the flatter centre and sharper transitions between the thighs using feature-aware local fits. The accepted chest and rear seat remain exact. Bra seam, cleavage and strap/clasp cleanup are reserved for post-processing.

The [protected under-breast trial and lower-body audit](protected-underbreast-notes.md) preserves more of the broad underside curve while filtering fabric detail. Its chest and butt appearance were accepted as the working base; the audit's substantial crotch rise motivated the correction above.

The [final-curvature correction trial](curvature-envelope-notes.md) adds direct control of the final surface's local quadratic residual to the inward envelope fit. It targets the dip-to-bump changes in the circled seat patches and compares the chest against the earlier candidate. Its under-breast curve changes motivated the protected trial above.

The [skin-anchored inner-envelope trial](inner-envelope-notes.md) fits average local curves on the raw 4x geometry, then continues a smooth inward correction from the surrounding skin. It adds no fixed thickness or garment lift. The original underwear stays at its original coordinates. Its relative dip-to-bump changes showed that smoothness of the correction alone was insufficient.

The [standalone underwear extraction trial](underclothes-extraction-notes.md) used the raw 4x relief and 6 mm separated body to produce separate bra and briefs shells. Its required lifts exposed a failure of the earlier body separation as an inner-body estimate. The shell construction passed static crossing checks after those lifts; that did not validate the inferred body shape.

The [4x shape/detail separation trial](body-shape-separation.md) combines neutralised geometry with the broad raw-minus-neutral displacement. It compares raw, blurred, neutralised and separated surfaces, with a labelled 0.5 mm inward allowance. The 6 mm trial best preserves the sampled seat, breast and cleavage shapes among the tested scales; existing mapping/wrap references remain unchanged.

The [body-specific cleanup](body-cleanup-notes.md) follows reconstruction: retain the underwear envelope, blur its normal-map relief, and rebuild all six removed-flap roots. The selected outputs keep **1x mapping / 2x or 4x wrap** roles. Neutralising the cloth normals is retained as a rejected shape-preservation comparison. No thickness offset is applied.

The [actual normal-map reconstruction](normal-map-reconstruction.md) now builds calibrated **1x AF-density mapping** and **2x/4x AF-density wrap** candidates from native mesh geometry and the installed game's normal textures. It includes matched vanilla-normal-map comparisons, native lineage, weights and rebound points. No smoothing or fabric filtering is applied. Generated flap-root closures remain uncertified; the earlier PN and cleanup outputs below are historical experiments.

**Reconstruction status:** the [native-normal comparison and diagnosis](reconstruction-diagnosis.md) demonstrates that the PN upscale introduces surface-direction errors absent from vanilla. The cleanup and local-repair candidates below are experimental symptom treatments and are not a validated fitting baseline. Normal-map textures have not yet been sampled.

The [larger-fold and recessed-line repair](surface-repair-notes.md) investigates reconstruction creases and replaces three folded lower flap-root disks. It provides a separate candidate with rebound landmarks; some inner-thigh and seat creases remain. This also qualifies the original orientation checks below: passing orientation against a native face did not rule out a folded generated cap.

The [fabric fold cleanup trial](vanilla-cleanup-trial.md) provides a separate smoothed comparison candidate. It reduces fine ripples with bounded changes and protects the cleavage; larger underwear construction creases remain. The original upscale and accepted landmark files are retained.

`reference_surface.py` builds the vanilla body reference from the stock top and leg skin, using the close-fitting stock smallclothes for the covered regions. It removes the tail flap, reviewed bra and hip flaps, and detached decorative details. Six exposed flap roots are closed with 28 explicitly generated cap triangles. The neck, wrists and ankles remain open for their separate body parts.

New vertices sample cubic PN patches built from the authored **mesh vertex normals**, so the dense surface gains real curvature between the original vertices. Original retained vertices remain fixed. Shared patch edges use common control points. Generated root caps stay linear, with shared boundary curves fixed, because their missing interior normals are not authored shape evidence. This implementation follows [Curved PN Triangles by Vlachos and colleagues](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Vlachos01.pdf).

The current density target is the mean physical triangle area of the AF Small chest and Medium B legs, independently for each slot. Conforming edge splits produce a conservative density: the generated reference is about 25 percent denser than this average target. This is an initial average density match; local AF density and AF connectivity are not matched yet. No AF shape displacement is applied to the vanilla reference.

This stage does not yet sample a normal-map texture. UVs, bone names and interpolated weights are retained alongside each triangle's source identity and barycentric coordinates. The OBJ is for geometry review; the NPZ also contains skinning and provenance. Covered regions retain the smallclothes envelope rather than inventing hidden naked anatomy.

### Reproduce locally

Requires Python and the packages in `requirements.txt`. Inputs are schema 1 MDL inspection snapshots with original MDL paths and SHA-256 hashes. The cleanup manifest is specific to the verified vanilla inputs and rejects other hashes. No game files are distributed in this branch.

Run from this folder in PowerShell:

```powershell
C:/Python310/python.exe reference_surface.py `
  --vanilla-top '../.work/uv-stock-lines-20261119/decoded/stock-top.json' `
  --vanilla-legs '../.work/uv-stock-lines-20261119/decoded/stock-dwn.json' `
  --af-top '../.work/resolver-preparation-20261118/bodies/af_top_01.json' `
  --af-legs '../.work/resolver-preparation-20261118/bodies/af_dwn_04.json' `
  --output outputs/vanilla-reference-v1
C:/Python310/python.exe render_review.py outputs/vanilla-reference-v1
C:/Python310/python.exe -m unittest -v
```

The local output folder contains the curved OBJ, a flat subdivision control with identical connectivity, a cleaned source OBJ, an NPZ with UVs and weights, comparison renders and a full numerical report. Generated meshes and game assets stay outside Git.

### Initial validation

The first cleaned reference contains 30,675 triangles and 15,383 geometric vertices. It has no reversed or degenerate triangles under the per-face orientation checks, no nonmanifold edges, and no cracks between shared PN patch edges within numerical precision. Its five open boundary loops are the neck, wrists and ankles. No retained original vertex moved during alias welding. Maximum curvature displacement from the flat control is 7.16 mm.

Regression tests cover planar preservation, curved shared-edge continuity, conforming density refinement and concave cap boundaries. Visual review compares the cleaned source, flat control and curved reference with geometry-derived shading. Global self-intersection, animation and physics validation remain future checks; triangle orientation checks do not certify these.

## Reusing the accepted wrap landmarks

The [Coatee chest investigation](coatee-chest-investigation.md) identifies equipment-owned breast skin missing from the stock smallclothes skin. It records a sharper geometric cleavage dip than the bra-based reference, and a proposed local reference update. That update has not been applied to the reference or these landmarks.

The [bottoms investigation](bottoms-investigation.md) compares stock briefs, Black Summer Tanga and No.2 Type B Leggings. The tanga is a close standard-vanilla comparison with verified local shared topology; 2B has substantially different seat and crotch geometry. Those findings are inspection results and do not modify the current body or point pairs.

`transfer_landmarks.py` reuses the 948 retained named point pairs from the earlier flap-free body-wrap work. The previously excluded flap points remain excluded: Point085, Point089, Point094 and Point134. AF Small chest and Medium B leg coordinates and triangle addresses stay unchanged, with Hip Dips and Soft Butt off.

Vanilla points are transferred through the old subdivision lineage to their native triangle material locations, then rebound to the new curved mesh's child triangles. Their positions follow the new curved geometry. Their corresponding material locations remain unchanged within numerical precision; no nearest-surface projection is used. Five points formerly addressed on removed faces are rebound at the exact same shared root boundaries: Point004, Point009, Point014, Point049 and Point054.

Run from this folder:

```powershell
C:/Python310/python.exe transfer_landmarks.py `
  --accepted-controls '../.work/flap-free-atlas-full-body-20261121/accepted-controls.npz' `
  --old-topology '../exports/Aetherform-ZWrap-inputs-20261119/ExportTopology.npz' `
  --old-lineage '../.work/density-only-body-grid-20261119/dense-source.npz' `
  --reference outputs/vanilla-reference-v1/vanilla-reference.npz `
  --output outputs/vanilla-reference-v1/landmarks
```

The output includes paired named point files, the unchanged AF target OBJ, a CSV, an NPZ and a transfer audit with input hashes. `Vanilla-Curved.points.json` belongs to `../vanilla-curved.obj`; `AF-Small-MediumB.points.json` belongs to `AF-Small-MediumB.obj`. Both selections are checked against their serialized OBJ triangle layouts. Point format is `name: [zero-based triangle index, barycentric A, barycentric B]`, with C equal to 1 minus A minus B.

For the planned **AF to vanilla** wrap, use AF as the floating mesh and the curved vanilla reference as the fixed mesh, with each mesh's matching point selection. This transfer stage prepares the correspondence; it does not run a wrap or change an existing Wrap project.

All 948 pairs transfer successfully. Maximum material-location error is below 0.000001 mm. Source points move a median 1.11 mm and a maximum 5.93 mm as they follow the reconstructed curvature. They lie on the exported mesh, whose chord approximation differs from the continuous PN patches by up to 1.10 mm at these landmarks. The four omitted identities are still omitted, and no new point pairs are introduced.

## Shared garment analysis and refit pipeline

Reconstruction now ends with a coupled source-layer solve in
`reconstruction_layers.py`. Bidirectional source samples at corners, edge
midpoints and triangle centres establish skin/clothing ordering and projected
clearance. The sparse inequality solve adjusts the two reconstructed layers
together, with stronger clothing fidelity, while keeping original native
vertices and open joins exact. Derived PN profile points can yield where their
old positions conflict with source clearance; the result records both adjusted
profiles and the actual hard-fixed set. Topology, UVs, weights and normal-map
targets are retained. Geometry normals are recalculated after coupling.

Outfit config may supply `layerSeparation` with `gap_limit` (source contact search
distance, default 8 mm), `smoothing_mm` (correction regularity length, default 3),
`cloth_fidelity` (default 8), `tolerance` (default 0.0001 mm) and
`maximum_iterations` (default 6000). `{"enabled": false}` reproduces the previous
uncoupled phase. This phase is part of reconstruction, before bindings or refit;
it does not lift the whole garment or smooth the whole garment envelope.
Finite source witnesses establish local layer constraints, not global collision
certification. Invalid triangle changes and unresolved solves fail explicitly.

`try_layer_reconstruction.py --base <frozen-run> --output <new-folder>` applies
the same coupled phase to an existing reconstruction for comparison.
`review_layer_reconstruction.py` renders the original with its real normal map
alongside the previous and constrained geometry, and checks both shoulders
against the source. The local test candidate and evidence are indexed
in `layer-reconstruction-trial.json`; earlier working meshes remain unchanged.

The general pipeline accepts `constructionSource` with a compiled source-analysis
folder and optional part classifications. `garment_automatic_construction.py`
derives the routing policy for every piece. It resolves the exact density source
bound into that analysis, validates the model hash and transfers native lineage.
`constructionAnalysis` remains available for replaying saved experiment policies.
After surface cleanup, `garment_deformation.py` routes analyzed hanging domains
through the shared support guide. Explicitly classified hanging parts override
incidental interior body-proximity labels. Skin, true support interfaces and
UV-backed attachments remain fixed.
The guide extends support movement over the source panel without an interior
body-attraction term. Review/export uses the resulting `deformation/mesh.npz`.

Hanging parts are included without front/rear masks or component-area cutoffs.
Mixed or unlabelled parts use source-supported connectivity and support-root
geometry. Detached components infer their upper support footprint from source
body support or their upper boundary. The final combined domain is checked for
support anchors. Rigid part classifications also protect native reconstruction
controls. These are garment-analysis decisions with no outfit-name branches.
The pipeline does not yet execute every historical rigid assembly or contact
constraint. Unresolved evidence is recorded in the classification report.
Runs without construction analysis explicitly warn that support routing was
skipped. Geometry acceptance remains a separate check; this stage produces a
shape candidate and does not bypass the earlier strict correction guards.

The stage also has a standalone CLI accepting `--reference`, `--mesh`,
`--attachments`, `--analysis`, `--policy` and a fresh `--output`. This permits
testing the new routing against frozen earlier runs without repeating or
changing their reconstruction, bindings or postprocess results.

`diagnose_etoile_shoulders.py --output <new-folder>` isolates shoulder clearance
through native geometry, authored-normal curvature, normal-map reconstruction
and refit. It includes separate skin/cloth curvature and relief ablations with
frozen original skin addresses, and renders the original with its actual normal
map. Its sampled distances locate failures; they are not a full collision audit.

`run_garment_pipeline.py --config <outfit.json>` runs density preparation, feature analysis, actual-normal reconstruction, UV/body binding, body-derived offset rotation, constrained edge fitting and source-relative surface post-processing. `garment-regression-2b.json` is an outfit-data example and regression fixture. Production geometry modules contain no 2B paths, named panty/stocking groups, height bands, material-0 skin rule or expected loop counts. Existing 2B scripts and assets remain frozen references.

Run from this repository with the existing NumPy/SciPy/Pillow/Shapely dependencies:

```powershell
$env:PYTHONPATH = ((Resolve-Path '../.work/garment-source/density-python').Path + ';' + (Resolve-Path '../.work/body-map-deps').Path)
$env:OPENBLAS_NUM_THREADS = '1'
C:/Python310/python.exe run_garment_pipeline.py --config garment-regression-2b.json
C:/Python310/python.exe -m unittest test_garment_features test_generic_two_b -v
```

Every run requires a new output directory. The supplied regression config points at an existing preserved run after first use; choose a new `output` value to reproduce. `run.json` records completed stages, input configuration, warnings and artifact hashes. Status `review_candidate` means the run completed; it does not imply in-game validation. Game-derived meshes, arrays and images remain local under ignored `outputs/`.

Outfit config supplies `snapshot`, decoded `assets`, `densityReference`, optional `densityGroups`, `densityFactor`, `bodyAtlas`, explicit `skinUvConvention`, and a new `output`. Optional `comparisonReference` makes matched, automatically framed comparison images when ordered topology matches. Optional `bodyRegion` restricts binding; otherwise region selection follows the source body. Paths are relative to the repository working directory or absolute. Optional `materialRoles` maps material IDs to `skin`, `cloth`, `rigid` or `unknown`; shader metadata normally identifies skin and supported clothing shader families. Unknown materials are reported and receive no skin-specific regularization. A rigid role protects geometric crease profiles; this is not a full rigid-plate mechanics solver.

`garment_analysis.py` detects shared material boundaries, open boundaries, branching chains and cycles, sharp native edges, and native skin profiles near contact rims. Profile distance is measured along native skin edges, with an automatic radius of three median native skin-edge lengths; optional `profileRadiusMm` changes that analysis policy. There are no anatomical coordinate cutoffs. Native barycentric lineage lifts protections to the refined mesh. Cloth sharpness alone is not made into a hard positional profile, because that can remove normal-map relief. All original native vertices remain protected.

The per-outfit `analysis.json` contains feature curves, material roles, skin face selection, native/profile protection IDs, source hashes and warnings. It is the place to label/review clothing edges, choose a curve's `shapeConstraint`, or add protection IDs for features not visible in material/mesh topology. Labels such as panty opening or stocking top belong in this data rather than solver branches. Texture-only boundaries within one material are not automatically segmented by this first analyzer. Use a new analysis file/run when adjusting the analysis; dependent run hashes and mesh lineage are validated. Separate stage CLIs are available in `prepare_garment.py`, `garment_pipeline.py` and `garment_binding.py` for this workflow.

The reusable body atlas is separate from outfit analysis. `prepare_body_atlas.py` takes `--source-body`, `--target-body`, `--correspondence`, `--native-uv`, and a new `--output` directory. Its native UV input has per-source-triangle `uv` and `valid` arrays. Existing body-native UV lineage must be exported once by the body's resource-preparation workflow; it is not inferred from garment shape. The atlas stores source/body region arrays, native UV validity, paired matching-topology body positions, aligned UVs, target normals and target corner UVs. `outputs/generic-body-atlas-v1/` adapts the currently accepted AF/vanilla resources without changing them. The explicit `ffxiv-mirrored-skin` convention handles this body's mirrored native skin layout before refined-corner interpolation; it is a texture-layout rule, not an outfit-specific exception.

`garment_binding.py` regenerates bindings from the atlas. It rejects conflicting material-corner witnesses and UV overlaps with different surface targets instead of hardcoding exception vertex IDs. Unknown regions retain filtered geometric attachment estimates; valid UV anchors remain hard constraints. `garment_geometry.py` obtains proper rotations from matching body geometry and fits any number of open or closed feature chains. `garment_pipeline.py` protects UV targets during edge fitting and protects detected curves/profiles during post-processing. Free post-process vertices may change offset lengths, as in the previous 2B trial. Topology, named weights and clothing UVs are retained.

The independently rebuilt 2B regression uses all shared stages, including density calibration and fresh bindings. It preserves every original native/profile control from the reference reconstruction and recovers exactly the same UV-backed mask and target anchors. Compared with the saved post-processed 2B result, 95% of vertices differ by less than 0.282 mm and maximum difference is 1.294 mm. These are close results, not bitwise-identical whole surfaces: the general analysis protects additional profiles and fits additional boundaries. See [bottoms-investigation.md](bottoms-investigation.md) and `garment-independent-trial.json` for local comparisons and checks. The broader shape review below extends this first regression. Synthetic tests cover arbitrary material IDs, rotated/translated garments, branched/open/closed features, ambiguous UVs, identity deformation and incompatible analysis lineage.

### Ten-piece shape review

`ten-piece-shape-review.json` indexes the historical ten-piece set run through the shared pipeline. Local gallery: `outputs/ten-piece-generic-v2/index.html`; contact sheets and individual native/reconstruction/AF front-rear-side images are in that folder. These are explicitly **shape previews**, not accepted custom fits. The target is the current AF Small chest / Medium B legs fitting mesh, rather than the historical solver test's Medium chest target. Diagnostic colors distinguish materials/skin; output columns use freshly computed geometric normals, not final textured game shading. Alpha textures are not applied.

The newer `current-nine-outfit-review.json` indexes the other nine outfits after
the source-layer correction. Its local gallery is
`outputs/nine-outfit-current-v1/index.html`. Eight outfits have newly generated
coupled reconstructions, bindings, refits, cleanup and comparison renders;
reviewed support domains are reapplied to Ao Dai and Credendum. The unchanged
native preparation, feature analysis and initial normal integration are hashed
cached inputs. `review_current_outfits.py` records code/input hashes and stage
completion, and never substitutes an old image for a failed current attempt.

The Coatee attempt stops at its orientation guard and has a separate current
proposal diagnostic, not an AF refit. `review_rejected_reconstruction.py` checks
the flagged faces against native orientation and actual triangle crossings;
its 52 relative-orientation changes are not confirmed new folds. The native
reference and all old meshes remain unchanged. `review_contact_lineage.py`
distinguishes new native contact regions from redistribution of existing
contacts, then measures interior nearest-skin depths at new refit regions.
`observations.json` in the new gallery records visible shape findings separately
from contact flags and the unresolved Coatee guard. Nineteen targeted checks
cover current-run provenance, retained controls, attachments, stopped-run
handling and preservation of previous trials.

`scorpion-reconstruction-stage-diagnosis.json` indexes a closer investigation
using that current Scorpion run. `diagnose_scorpion_reconstruction.py` renders
original normal-mapped shading, linear subdivision, PN scaffold, actual-normal
integration and separation with matched cameras. It also compares source-field
shading and isolated outlines, measures triangle texture footprints and normal
variation, and keeps maximum interior movement distinct from silhouette change.
The main observed loss is crisp rim/rivet relief during integration; most outer
cut shape remains. Historical armor labels do not currently supply plate/rim
constraints to this reconstruction. `probe_scorpion_normal_prior.py` reproduces
the current shoulder solve on its independent component, then changes only its
position prior. A stronger prior reduces movement but does not recover sharp
profiles, so that probe is diagnostic only. Local gallery:
`outputs/scorpion-reconstruction-stages-v1/index.html`. Existing working meshes
and solver settings are unchanged.

`scorpion-rim-and-material-normal-diagnosis.json` separates two subsequent
checks. `compare_rebuilt_material_normals.py` applies the original texture and
strength in a UV-derived tangent frame recalibrated to the stored source axes;
most crisp surface definition returns, while some underlying waviness remains.
This diagnostic is not an exact reproduction of game tangent generation/PBR.
`trace_scorpion_rim.py` finds the circled outer arch still consists of eight
original straight spans. Every added boundary point is protected through all
reconstruction phases, so the rim moves exactly zero while the interior curves.
Opposing sheets coincide there but have separate topology. A future smooth rim
needs a free-silhouette boundary policy and synchronized sheet curves, distinct
from fixed seams/supports. Local comparison gallery:
`outputs/scorpion-rim-diagnosis-v1/index.html`. Working meshes and material
assets remain unchanged.

The subsequent `scorpion-reconstructed-rim-trial.json` indexes the free-rim trial
inside reconstruction. `reconstruction_boundary_curves.py` builds a continuous
source-anchor curve with tangents constrained by the actual source normal-map
field; neighboring anchors resolve direction along the tangent plane. It writes
shared edge controls into the selected position patches and updates their
interiors **before** normal integration. Opposite front/back normal signs are
handled without cancellation, and coincident sheets receive identical boundary
geometry. This is not a smoothing pass on the finished reconstruction.

Reviewed open arcs can be supplied as `reconstructionBoundaryCurves` in outfit
config or analysis JSON. Each entry has `id`, `kind: "free_silhouette"`,
`nativeVertices` (an ordered open chain in the orientation-aware welded native
topology), and optional `tangentPriorWeight` (default 0.01). Exact source/control
hash validation and boundary-span checks apply. Native anchors and unselected
boundary controls remain unchanged; the normal solve uses the new curve as a
boundary condition. Saved analyses without the field retain their previous
boundary treatment. Fresh garment analysis now detects free rims automatically.

`garment_free_rims.py` identifies coincident opposing-sheet outlines, preserves
sharp corners, and excludes material/skin joins, explicit native attachment
vertices, ambiguous incident surfaces and sampled skin-contact neighborhoods.
The shared reconstruction uses actual source normal-map tangency to set their
boundary patch controls before integration. Candidates whose normal evidence
cannot establish a forward curve remain fixed with an explicit diagnostic.
Single-sheet hems and smooth closed loops remain unresolved rather than being
treated as free solely because they are open boundaries. Outfit configurations
can supply `nativeAttachmentVertices` from construction analysis; explicit
`reconstructionBoundaryCurves` policies still fail on invalid evidence.

`review_detected_rims.py --output <new-folder>` rebuilds the saved outfit set
from native preparation. It does not reuse the old PN/normal integration and
does not replace working meshes. Rejected reconstruction stages remain explicit.

The original support-routing trials were posterior-only. That restriction was
incorrectly retained when the method became general: front hanging panels on
Ao Dai and Credendum remained body-driven. The current
`construction-*-all-drapes.json` policies have no front/rear halfspace filter;
Ao Dai includes the front components of the analyzed mixed-support shell, and
Credendum includes its separately classified front hanging panel. Body/skin
operations were given priority in those trials. In the current analysis-driven
path, an explicitly classified hanging part overrides incidental body-proximity
labels in its interior; skin, real interfaces and UV attachments stay fixed.
Mixed armor/body regions are not automatically declared draping.
Those policy files are immutable trial references. The current general path
builds domains from analysis inputs on every piece rather than selecting outfits
through this historical policy list.

`review_front_drapes.py` reproduces the retained rear domains and compares the
newly routed fronts against both source and previous refit. Local results are in
`outputs/all-analyzed-drapes-v1`. The accepted rear shapes did not regress;
the remaining front bands were an omission in routing coverage. Edge strain is
a source-shape diagnostic, not a collision/physics acceptance metric.

The subsequent `ao-dai-dimple-diagnosis.json` traces five annotated front marks
to hard native-vertex controls inside normal integration. They are absent from
the PN scaffold, and layer separation does not move their local neighborhoods.
The upper two are raised points; the lower three are pits. Source texture relief
interacts with the fixed positions rather than the drape guide creating them.
`diagnose_ao_dai_dimples.py` records the source-addressed stage comparison;
`probe_ao_dai_dimple_controls.py` compares texture/no-texture targets and a
diagnostic relaxation of interior native pins. Relaxation substantially reduces
pinching but also changes the broad surface, so it is not a production policy.
The isolated probe is not an exact whole-garment replay. Working meshes and
production constraints remain unchanged; a subsequent fix must distinguish hard
attachments/construction controls from interior sampling vertices while keeping
the authored broad shape.

Fresh analysis now uses `analysis-cloth-interiors-v2`: cloth-only native samples
can move during normal integration. UV chart boundaries and cloth polygon angles
alone do not create hard controls. Physical boundaries/material joins, rigid
construction, skin, explicit attachment addresses and analyzed support interfaces
remain protected. Rigid source-part classifications are consumed even when cloth
and armor use the same shader. Normal-map strength and density are unchanged.
Historical analyses retain their recorded control sets until reanalyzed.

`garment_construction_controls.py` transfers the existing construction analysis
by native lineage before reconstruction and protects hanging-panel interfaces.
Both normal integration and layer separation consume the hard-control set.
Layer spacing uses the positively separated reconstructed rest surface when the
linear split requests a contradictory wider gap. Original and scaffold gaps are
both recorded. Scaffold overlaps retain the original positive clearance target;
penetration and orientation guards remain enabled. Applying compatibility only
at fully fixed witnesses was insufficient: neighboring movable witnesses could
still make the same fixed curved joins mathematically infeasible.

If a normal-height clearance correction folds faces, the reconstruction expands
the detected failure neighborhood by mesh connectivity and allows vector
displacements there. `reconstruction_layer_vector.py` solves layer separation
and positive projected triangle area together. Fixed controls have no solver
degrees of freedom. This is a shared fallback driven by failed geometry checks,
with no garment names or anatomical masks. The normal-height solve remains the
first path. Both the rejected scalar attempt and accepted repair are recorded;
clearance and orientation checks still reject an unsuccessful repair.

Reconstruction NPZs expose all source native addresses as `sourceNativeVertex`;
`fixedNativeVertex` now contains only the fixed native subset for fresh analyses.
`reconstructionReleasedNativeVertices` and `reconstructionHardVertices` in the
analysis make that distinction explicit. Skin/rigid/unknown interiors are not
released. `rerun_ao_dai_cloth_interiors.py --output <new-folder>` performs fresh
analysis, normal reconstruction, bindings, refit, surface cleanup and front/rear
support routing from preserved density preparation. It renders the full garment
against the previous support-driven AF result; the shape-preview correction
policy matches that previous comparison and leaves production guards unchanged.

`review_latest_ten.py --output <new-folder> --initialize` configures the same
automatic analysis path for all ten saved pieces. It has no outfit-policy map.
The source analysis is located by model hash, and its density lineage comes from
the compiler's bound input manifest. Run the initialized cases with the same
command without `--initialize` (optional `--only` partitions independent workers).
Only density preparation is reused: analysis, reconstruction, bindings, refit,
cleanup, support routing and all images are fresh. Code snapshots and per-stage
provenance are saved. `review_latest_ten_outputs.py <folder>` builds the review
gallery and marks rejected attempts without substituting historical refits.
`review_current_outfits.py` is archived and refuses new CLI runs: it reused
partial reconstruction stages and supported only a selected policy list.
The latest full run is indexed in `general-analysis-ten-review.json`.

The remaining clipping and waviness investigation is indexed in
`neutral-transfer-diagnosis.json`. `diagnose_neutral_transfer.py --model <model>`
audits saved stages; `--render` writes matched mapped and geometry-only crops,
and `--summary` verifies all ten input hashes and builds the local gallery at
`outputs/neutral-transfer-diagnosis-v1/index.html`. No working fit is changed.
Étoile's new sleeve contact starts in the initial AF transfer, while 2B's skin
variation is already visible in its sampled target-anchor surface. Stored AF
normals match freshly computed normals exactly. The precise correspondence and
surface-evaluation contribution remains under investigation. These reports
distinguish inherited signed-depth samples from new contact and do not claim
an exhaustive collision check or classify all curvature change as unwanted.

`etoile-transfer-clearance-review.json` indexes the implemented general remedy.
`garment_transfer_clearance.py` derives source-addressed layer constraints from
the analysis skin classification and geometry. It retains the smoothed transfer
and minimizes a correction with the same 18 mm smoothing energy, with skin and
UV attachments fixed. Clearance follows body-rotated source normals and is
checked again after curves, cleanup and support routing. Cleanup now also
protects non-UV skin participating in the layer relationship. Normal-only
correction gains local tangential freedom if required to prevent face reversals;
incompatible hard controls are reported rather than weakened. No garment IDs
or anatomical masks enter the shared solver.

The separate Étoile replay reuses the saved reconstruction, bindings, analysis
and support policy. Sampled penetration falls from 2.169 mm to zero, and all
132 native skin/clothing contact pairs introduced beyond the original disappear.
No triangles reverse relative to the previous final mesh. UV attachments,
topology, clothing/skin UVs, weights and lineage remain unchanged. Original
contacts and existing shape-preview limitations remain distinct. The full
gallery is `outputs/etoile-constrained-transfer-v2/index.html`; mapped and
geometry-only sleeve comparisons include the unsmoothed diagnostic. Its first
attempt, which exposed movable non-UV skin in cleanup, is retained separately.
The reporting-only support replay verifies identical geometry while recording
the final clearance correction in movement statistics. Other outfits have not
yet been rerun. Run `review_transfer_clearance.py --output <new-folder>` to
replay Étoile, and the `test_garment_transfer_clearance` and
`test_transfer_clearance_results` modules for the new constraints and saved trial.

The Étoile follow-up `diagnose_etoile_clearance.py` isolates the binding-stage
18 mm displacement smoothing. The worst sleeve component has 2,007 vertices
and no UV pins, disconnected from the skin graph. Skin follows exact UV-backed
targets while cloth displacement is independently averaged; at the worst sample
this introduces 2.276 mm inward relative movement. Bypassing only this smoothing,
with the same anchors, body rotations and offsets, reduces maximum sampled
penetration from 2.152 mm to zero in the flagged regions. Removing offset rotation
instead retains 2.168 mm. The mapped comparison is saved beside
`paired-layer-diagnosis.json` in the diagnostic output. This is a cause-isolation
experiment, not an accepted unsmoothed fit or a global collision guarantee.

The neutral-default rerun is indexed in `neutral-ten-review.json`. It is prepared
with `review_latest_ten.py --output <new-folder> --initialize --analysis-batch
outputs/ten-current-general-analysis-v4`, then run without `--initialize`.
The ten saved analyses and construction policies are reused exactly; later
geometry stages are recomputed. `render_garment_materials.py` shows original,
neutral reconstruction and AF refit with full original normal textures and
strengths. It rebuilds UV tangent frames on each surface, transporting the stored
source frame only where UV triangles are collapsed. Retained source UVs are used
for comparable skin normal sampling. This is matched diagnostic lighting, not
the game PBR renderer.

`rerender_garment_batch.py` can regenerate only material views after the geometry
and audit stages have completed. It archives the original render attempts, saves
a separate render-code snapshot and verifies that the mesh/reference/analysis
hashes do not change. The neutral ten-piece run uses this path for the corrected
collapsed-UV tangent calibration; its original geometry-code snapshot is retained.

The subsequent `reconstruction-texture-input-trial.json` compares the retained
full-map result with separate neutral-input and filtered-input reconstructions
of Scorpion and 2B. `probe_reconstruction_texture_inputs.py --model <model>
--mode neutral|filtered` keeps the current density, analysis and protections,
then reconstructs, binds and refits into a new trial directory. `--render`
compares all three inputs with the full original normal maps applied, and also
provides geometry-only views. Filtering averages decoded tangent-normal vectors
and normalizes them, with sigma 8 texels at 2048 resolution; it is one diagnostic
blur scale, without semantic or UV-island padding classification. Neutral input
is the strongest result in these sampled regions. A geometry-only front section
confirms that 2B's compression/bulge remains, with less than 0.8 mm change from
the current reconstructed skin profile in the sampled window. Some waviness
still appears during AF reshaping. Local gallery:
`outputs/reconstruction-texture-input-trial-v1/index.html`. These four completed
trial refits preserve the working meshes and do not change production policy.

`ao-dai-shoulder-diagnosis.json` indexes the subsequent shoulder-peak investigation.
`diagnose_ao_dai_shoulders.py` traces original normal-mapped shading, linear split,
curved scaffold, normal integration, layer separation and the full AF result.
`probe_ao_dai_shoulder_normals.py` replays the upper shell and compares original
texture targets, texture-disabled targets and 16-sample targets. The ledges arise
inside normal integration: texture-driven vertical displacement is about
8–11 mm at the sampled peaks, and dense normal sampling retains it. Removing
the texture leaves less than 0.25 mm displacement there, while also discarding
intended ornament. The isolated replay agrees within 0.017 mm. These are main-
shell vertices; separation leaves them unchanged. This diagnosis changes no
working meshes or reconstruction policy. A subsequent solution should constrain
the broad contour while solving local relief inside reconstruction.

`try_scorpion_reconstructed_rim.py --output <new-folder>` applies the reviewed
right-shoulder arc through the shared reconstruction entrypoint.
`review_scorpion_reconstructed_rim.py --output <trial-folder>` compares it with
the preserved result using matched material-normal shading and audits curve
continuity, paired sheets, native controls, payload and local crossings. Local
gallery: `outputs/scorpion-reconstructed-rim-v1/index.html`. The earlier nine-
outfit review remains a versioned baseline; its provenance tests verify the
published implementation used for that run instead of relabelling old images
after engine changes.

`review_garment_batch.py --manifest <cases.json>` performs this offline review. It bounds proposed correction movement, records orientation changes and marks intersection checking as deferred for shape-focused previews. The strict production geometry guard is unchanged and restored after each case. Passing preservation audits does not clear the geometric warnings. Per-case source configurations, material extraction specifications, stage outputs, reports and preview OBJs remain under ignored `outputs/`. `audit_garment_batch.py --manifest <cases.json>` checks finite geometry, protected positions, lineage, clothing UVs and streamed hashes of the named weight payloads.

This wider set required `garment_topology.py`: coincident opposing normal domains on double-sided cloth must not cancel into a zero normal or a zero displacement direction. It keeps those orientation sheets separate and uses barycentric lineage to find native control IDs, including coincident coordinates. Ordinary compatible shared surfaces retain their previous aliases. This resolves the observed cancellation; it is not a complete proof of physical seam/layer relationships, which remain an analysis/constraint topic. The existing 2B reference assets are unchanged.

An optional outfit config `densityControl` can reuse the measured edge-length threshold of a prior flat density control. The refined face count is checked against the same 3% density tolerance; this reuses density calibration, not fitted geometry. New density reports record `maxEdgeMm`. The preview runner can resume completed reconstruction/binding and preserves incomplete stage folders. Reported worker-attempt seconds exclude earlier completed preprocessing on resumed cases and are not full runtime benchmarks. Dense coats in this set reach roughly 400,000–442,000 triangles at the requested 4x density, so the earlier 2B performance result is not representative of every outfit.

The experimental 2B smoothing line has been reverted in full. Tracked code is
restored to `e70a3bd`, retaining the earlier Etoile clearance fix. This also
removes the optional common-body field; the working comparison mesh is the
original `outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/deformation/mesh.npz`.
All trial output meshes, renders and code snapshots remain intact on disk and
the rejected implementation remains in Git history. Existing mesh resources
were not regenerated or overwritten. `smoothing-rollback-review.json` records
the decision, twelve passing clearance tests and alternatives.

A read-only probe of the original saved stages finds that the marked rear
edge's geometric turn rises from 3.35 degrees in reconstruction to 9.01 degrees
in the initial transfer, before cleanup, ending at 8.70 degrees. This is a local
lead, not a complete diagnosis of the wobble. The next investigation should
isolate body-anchor displacement and offset rotation. Alternatives to another
smoothing pass are a temporary coarse gear control surface with dense-detail
transport, or local shape preservation inside the main constrained refit solve.
Neither alternative has been implemented or selected yet.

`initial-transfer-review.json` records the read-only 2B anchor/offset ablation.
`python diagnose_2b_initial_transfer.py --output <new-folder>` exports source,
anchor-only, rotation-only and combined diagnostic surfaces. The combined
variant reproduces the original saved initial transfer exactly, without curve
fitting, cleanup or a new refit. Front/back/side comparisons with original
normal maps on and off, cropped rear views and per-vertex contribution fields
are under `outputs/2b-initial-transfer-v1`. Rotation-only keeps source anchors;
it is not an AF fit. Diagnostic exports retain source UVs for normal-map
comparability; the existing fitted UVs and bindings are not modified.

The marked edge turns 3.35 degrees in the source, 10.68 with anchor movement
alone, 7.16 with offset rotation alone and 9.01 in the combined initial transfer.
Angles are nonlinear, so those values are not additive contributions. In the
checked region the larger increase is already present with anchor movement.
One vertex is interpolated beside three UV-backed vertices and receives a
4.12 mm anchor-smoothing adjustment. Raw unsmoothed anchors make the marked
edge worse (31.54 degrees), so this does not justify removing anchor smoothing.
The next lead is mixed-anchor continuity and source-offset consistency. All
original resources remain hash-verified unchanged; no new solver is adopted.

`anchor-boundary-review.json` records the next read-only lookup audit.
`python diagnose_2b_anchor_boundary.py --output <new-folder>` replays the saved
UV lookup mask exactly and traces the original screened interpolation row.
At marked vertex 1441, source UV lookup fails while the wrapped UV chart has a
hit; the gap is about 5.45 texels at 2048 resolution, not a floating-point seam
rejection. The geometric fallback and the wrapped UV path select source points
7.10 mm apart. The latter triangle mixes native, donor and estimated corners;
the simplified body atlas does not retain those confidence labels.

The interpolated displacement is 96.26% neighbour-driven in that row. It
reconciles displacement values, not paired source/target coordinates or
cross-boundary slopes. A single-point UV displacement substitution makes the
marked turn worse, so the audit does not propose it as a fix. Coverage plots,
per-corner lookup replay and provenance are under
`outputs/2b-anchor-boundary-v1`. The next task should examine a consistent,
confidence-aware correspondence transition with the source offsets and
rotations included. All existing meshes, binding resources and production
code remain unchanged.

Correction to the native-only boundary audit: **the marked area does have donor
UV coverage**. Viera legs covers vertex 1441's exact UV in both registered and
boundary-conforming donor data. The generic binder did not consult the donor
source lookup and therefore treated available evidence as missing. The source
UV mask in the simplified atlas must not be treated as the complete native,
donor and wrapped correspondence resource. `correspondence-transition-review.json`
records this implementation error and the separate corrected-data experiment.

`garment_donor_evidence.py` reuses the saved donor lookup and regional priority,
retaining native observations. It recovers 1,359 additional skin observations
for 2B, bringing native-plus-donor coverage to 4,470 of 4,640 skin vertices.
`python try_correspondence_transition.py --mode direct-donor --output <new-folder>`
tests exact donor source points with the paired AF UV target and body rotation.
All original native source/target anchors, frames and UV corners remain fixed.
The existing displacement extension runs only on genuinely unobserved gear.
`--mode continued` retains an experimental coordinate-continuation comparison;
it is not the default data-restoration test and is not adopted.

The direct-donor result under `outputs/2b-correspondence-transition-v6` is
**rejected**: the marked initial turn worsens to 36.30 degrees, 18 faces reverse
against the old initial transfer, and downstream clearance stops. The plots
therefore show an initial-transfer diagnostic, not a successful final refit.
Restoring omitted UV evidence does not by itself establish that source-donor
and target sampling are paired correctly. Original accepted meshes and source
resources remain intact; no production default has been changed. Both trial
and control use an explicitly recorded, scoped positive-fixed-join compatibility
rule from reconstruction; overlaps and movable clearances remain enforced.

`uv-estimate-transition-review.json` separates the remaining estimated gear
vertices from estimates inside the underlying AF correspondence map. Run
`python diagnose_uv_estimate_transition.py --output <new-folder>` for the
read-only audit and figures (`outputs/2b-uv-estimate-transition-v2`). The marked
faces are fully UV-observed after donor restoration, but their AF chart samples
include an estimated source-map corner. At donor vertex 1441 the physical donor
point fits the same wrapped triangle within 0.040 mm, whereas UV lookup selects
a source point 2.474 mm away. Evaluating the two addresses on AF gives positions
5.146 mm apart. This points to a source-pairing/parameterization inconsistency
at the observed-to-estimated map transition, not missing donor coverage.

Thirty-six source-native UV pins also sample estimated source-map corners;
one is adjacent native vertex 3709. Source-native validity alone therefore does
not establish fully observed source-to-target pair confidence. The geometric
comparison is a diagnostic, not a proven corrected map. No native anchors,
estimated corners, UVs or working meshes have been changed by this audit.

The causal follow-up (`diagnose_source_rebase.py --output <new-folder>`, results
in `outputs/2b-source-frame-diagnosis-v2`) corrects the earlier focus on the
adjacent 9-degree boundary edge. Scanning every edge in the same 25 mm region
finds the largest added fold at edge 305–3709, faces 1712/1925. **All four
vertices are native-UV-pinned.** Its geometric turn rises from 0.90 degrees in
the source to 56.59 degrees in the original initial transfer. Replacing every
estimated vertex cannot change those two faces at all. This explains why
estimated-region continuation and smoothing left the principal crease intact.

The binder obtains source anchors from native vanilla UV triangles, but the AF
target address and rotation come from the wrapped AF source map. At the four
principal-fold vertices those source representations differ by 0.80–3.59 mm.
Using the paired wrapped-source coordinates only in the anchor-displacement
term reduces the principal turn to 11.76 degrees; changing only the offset term
worsens it to 63.10 degrees. Rebasing both gives 14.57 degrees. Target addresses,
target positions, rotations, source geometry, UV mask and topology stay
unchanged in these isolated probes. The principal artifact is therefore already
encoded in hard-pinned anchor displacements; it cannot be attributed solely to
the gear's UV/estimated boundary or repaired by a smoother that preserves those
positions.

This establishes a source-pairing contribution, **not an approved fix**. Rebasing
changes source attachment endpoints and the full-skin p95 turn slightly worsens;
it is inappropriate to silently substitute this result for the working fit.
The paired source map must be validated before hard attachments are formed.
An independent perfect-rigid-input control also proves the current displacement
interpolator is not rotation invariant (3.95 mm error at 10 degrees), but that
separate defect cannot explain a fold whose four vertices are already pinned.
The diagnostic reproduces the saved initial transfer, records input hashes,
and verifies that every original mesh, atlas and mapping remains unchanged.

The subsequent decision is to stop the 2B crease-repair experiments and retain
the accepted working mesh as a custom-refit reference. None of the experimental
smoothing, correspondence or source-rebasing probes is promoted to the general
solver. The fresh ten-piece clearance rerun is separate from that deferred work.

The completed rerun is indexed in `clearance-rerun-review.json`, with the local
gallery at `outputs/ten-clearance-rerun-v1/index.html`. All ten use the unchanged
current solver, saved garment analyses and constraints, fresh neutral
reconstruction and original normal maps. Nine finish; 2B stops at refit because
clearance conflicts with fixed attachments. Its older mesh is not substituted
for a fresh result or changed. The same bounded shape-preview correction policy
as the prior batch is retained; this is not a game/physics acceptance run.

Across the union of old and new flagged source regions, final sampled depths
are: Cotton 3.530 mm (previous 4.218, original vanilla 2.544), Holy Rainbow
1.400 mm (previous 1.355), and Hesychast 0.191 mm (previous 2.589). Ao Dai,
Lunar Envoy, Etoile, Scorpion and Credendum measure zero in the reviewed regions;
Mistwake has no contact flags and therefore no flagged-region depth samples.
Holy Rainbow's samples deeper than 0.1 mm decrease from 96 to 10 even though
its peak depth slightly increases. Passing the finite source-clearance witnesses
does not imply that all other surface samples are clear.

`review_clearance_rerun.py <batch-folder>` performs native-contact lineage review,
compares the same source faces on original/previous/fresh meshes, verifies input
hashes and preservation, and creates the gallery and two contact sheets. All nine
completed cases preserve topology, weights, bone names, source lineage, clothing
UVs, reconstruction hard controls and downstream UV attachments. Their source
reconstructions exactly reproduce the previous neutral geometry. Etoile's final
positions also exactly reproduce the accepted constrained-transfer replay.
Working meshes, body atlases and mapping resources remain unchanged.

The 2B stop in that rerun was subsequently traced to 18 false clearance
constraints. Every offending clothing sample lies on an edge shared with skin.
The join remains closed; projecting from another nearby skin point to that edge
measures curved-surface separation, not clothing thickness. The shared witness
builder now excludes samples on true shared skin/cloth vertices or edges in both
reconstruction and transfer. Identity, not coincident position, establishes a
join. Interior samples and independent layers retain their clearance rules;
the fixed-attachment and overlap guards remain active. No anatomy or garment IDs
enter this fix. `test_shared_join_clearance.py` covers curved joined surfaces,
coincident independent domains, genuine layer spacing and face interiors whose
corners lie on a join. The broader related regression run passes 96 tests.

`outputs/ten-shared-join-rerun-v1` is the fresh ten-piece rerun of this correction.
Its analyses and construction policies are reused unchanged; reconstruction,
bindings, refit, cleanup, support routing and normal-mapped renders are new.
The source reconstructions may change because false join witnesses are removed
there too. `review_clearance_rerun.py <new-batch> --compare-batch <prior-batch>`
also samples the union of all flagged source regions on the pre-fix batch for a
direct comparison. The previously accepted meshes remain separate resources.

All ten outfits in that rerun now complete, including 2B. The saved review is
`shared-join-clearance-review.json`. Audits find zero retained shared-join layer
witnesses, valid residuals for all remaining clearance constraints, unchanged
saved analyses/inputs and preserved topology, weights, source lineage, clothing
UVs and protected controls. Source and final geometry can differ from the last
batch because artificial join-thickness constraints are removed during
reconstruction too (maximum reconstruction change across the set: 3.634 mm).
The earlier accepted meshes and review artifacts are hash-verified unchanged.
The independent 2B crease remains deferred; this run enables no experimental
smoothing or correspondence changes.

The residual same-region depth samples remain essentially unchanged: Cotton
3.531 mm, Holy Rainbow 1.400 mm, Hesychast 0.191 mm. Ao Dai, Lunar Envoy, Etoile,
Scorpion and Credendum measure zero in the reviewed regions; 2B and Mistwake
have no skin/clothing contact flags. The gallery and two contact sheets show
fresh original/reconstruction/refit comparisons with the original normal maps
applied throughout. These remain shape previews under the established review
policy, not a claim of global collision freedom or custom-fit acceptance.

`remaining-clips-facing-review.json` qualifies the three residual depth maxima
using winding, original-source orientation, full-garment depth buffers and
geometric occlusion rays. The closeups are under
`outputs/remaining-clips-closeups-v2`; `inspect_remaining_clips.py --output
<new-folder>` reproduces them without changing any fit. Exterior panels keep the
whole mesh for depth testing; the isolated two-sided panels are labelled
cutaways. Circles mark the cloth samples; cyan crosses mark their paired skin
points. Material normal maps remain on in the original and AF exterior panels.

Holy Rainbow's 1.400 mm maximum is outward-facing and exposed at the rear upper
edge. The skin point is unobstructed from the inspected rear directions and
shows through over the cloth. Hesychast's 0.191 mm maximum is inward-facing
armhole return/lining, already inward-facing in the native source, covered by
outer cloth (about 9.5 mm along the nearby skin normal); it is not an exposed
outer-surface clip in the inspected views. Cotton's 3.531 mm maximum lies on a
downward-facing crotch/leg-opening closure. Both the cloth sample and paired
skin point are occluded in the shown full-mesh views. This does not establish
that every Cotton overlap is invisible from every possible camera or pose.
Consequently the residual depth table must not be read as three equivalent
visible outer-surface clipping defects. No solver or fit was changed by this
read-only review.

The subsequent boundary audit (`contact-boundary-review.json`, reproduced by
`diagnose_contact_boundaries.py --output <new-folder>`) confirms two general
issues in Holy Rainbow, Hesychast and Etoile. Near-coincident source open
skin/clothing boundaries follow independent refit fields. Holy Rainbow's
reviewed source pair is within 0.000368 mm, yet separates by 3.186 mm after refit;
Hesychast's pair starts within 0.002544 mm and separates by 3.179 mm. Separation
is already present in the initial transfer. These are contour mismatches, not
the shared-vertex clearance bug fixed earlier. Candidate pairs are diagnostic
evidence, not a rule to weld all coincident sheets.

The openings do receive density subdivision. The sampled 44.3 mm Holy Rainbow
edge has nine refined points per side, and the 24.37 mm Hesychast edge has five.
Those points remain on straight protected source spans (source chord deviations
below 0.0001 mm). In the Holy Rainbow refit the skin span bends 4.429 mm from its
endpoint chord while the matching clothing span bends only 0.340 mm. The free
rim classifier explicitly excludes the source skin-contact neighbourhood and
skin boundaries; smooth closed rims also lack a periodic policy. Thus increasing
density does not reconstruct the outline curvature at these interfaces.

The proposed next change is an explicit contact-contour category in garment
analysis: reconstruct curved interface outlines from source normal/tangent
evidence and neighbouring outline anchors, then keep the skin cutout matched to
the garment contour with a local transition into the body surface. Boundary
position constraints need to be distinguished from fixed interior UV-backed
body positions; UV coordinates, separate normal domains and skinning payloads
can remain intact. This audit makes no fit or production-solver changes and
does not claim that this contour-coupling solution is already implemented.

Contact contours are now a general garment-analysis category, implemented in
`garment_contact_contours.py`. Native open skin/clothing edge copies within
0.01 mm, and shared skin/clothing material edges, establish positional contact
relations without merging UV, normal or skinning domains. Ambiguous multiple
matches are reported. Saved legacy analysis is preserved; reconstruction derives
the contact policy from its source geometry and serializes it into the new
reference mesh for subsequent stages.

Reconstruction uses source-normal-guided periodic or open outline curves with
explicit corners. Near-skin rims include single-sheet and crease domains as well
as opposing sheets. Nearby parallel return/ridge edges share the contour bend
so a thin rim retains its profile instead of curving its individual edges
independently. Curve construction retains its native outline anchors; released
cloth interiors retain the existing reconstruction freedom. Original texture normals
retain their final shading role under the existing neutral reconstruction mode.

During refitting, clothing controls the shared outline. Skin cutout boundaries
follow it through a local smooth transition; the same contour constrains later
cleanup and support routing. UV coordinates and body positions outside that
transition remain fixed. Primary native garment outline anchors remain fixed.
The transition checks for new reversed or collapsed triangles. Source and refit
layer guards remain active: only source-coincident contacts are excluded from
thickness witnesses, retaining positive clearance to other nearby layers.

`test_contact_contours.py` exercises closed outlines, corner preservation,
separate position aliases, local transition extent, source anchor preservation,
thin return profiles and retention of unrelated layer-clearance constraints.
`review_contact_contours.py --batch <fresh-batch> --output <new-folder>` renders
matched previous/current reconstruction and AF closeups with original material
normal maps. It records contour gaps, source curve bend, payload preservation
and UV displacement outside the intentionally adjusted transition. These remain
shape previews under the established batch-review policy; contour agreement is
not a global collision or animation certificate. Accepted meshes are not
overwritten by the trials.

The verified three-outfit run is `outputs/contact-contours-three-v4`; its
closeups are in `outputs/contact-contours-closeups-v4`. The published manifest
is `contact-contour-implementation-review.json`. All 103 relevant tests pass.
Final maximum paired-boundary gaps are 0.000368 mm for Holy Rainbow, 0.003791 mm
for Hesychast and 0.000989 mm for Etoile. The reviewed source-face regions have
no final penetration samples over 0.1 mm; Holy Rainbow's previously exposed
1.400 mm rear-edge overlap measures 0.000136 mm in the current samples. Final
native garment outline anchors, downstream boundary positions and UV-backed
body positions outside the adjusted band show zero drift. Topology, weights,
bones, source lineage, clothing UVs, saved analysis inputs and earlier resources
are verified unchanged. The full ten-outfit analysis check passes; this change
reruns complete fits only for these three outfits. The deferred 2B crease work
remains disabled.

Cotton Smalls has now also had a fresh fit using the contact-contour solver,
followed by a read-only closed/spread pose comparison against the original
vanilla mesh and saved AF fit. `cotton-pose-review.json` records the checks.
`review_cotton_poses.py --output <new-folder>` reproduces neutral, inward-three-
degree and outward-twenty-degree hip poses on the installed native skeleton,
retaining every named weight. These are controlled linear-skinning tests, not
game animation or physics playback. Six motion invariant tests pass; rest
skinning reproduces the inputs within 3.5e-13 mm. Earlier resources remain intact.

The front centre/gusset V-shaped recess marked in the render is original
normal-map detail: it is also present on vanilla and disappears when the map is
disabled. `inspect_cotton_seam.py` produces the matched on/off closeups. This is
separate from six actual rear-underside cloth triangle reversals in the spread
pose, on source faces 149 and 220, visible from low rear directions. Those occur
on the latest vanilla reconstruction and latest AF refit; the original and saved
AF refit have zero reversed crotch faces. Closed poses have zero there on all
four inputs. The source of that pose regression remains to be diagnosed; no
geometry, weight or pose repair was made. `inspect_cotton_crotch.py` records the
localized crossing and orientation checks. Normal-mapped front/rear/underside,
full-leg and geometry-only sheets remain under `outputs/cotton-closed-spread-v1`;
low-rear closeups are under `outputs/cotton-crotch-detail-v1`.

Nearest signed-depth warnings also occur on native vanilla without interior
crossings. Consequently the earlier 3.53 mm sample must not be treated as proof
of a visible 3.53 mm clip. The pose review distinguishes sampled depth, actual
crossing segments, face orientation and exterior occlusion. Crossing pair counts
depend on density and are not comparable native/dense penetration magnitudes.


Density/runtime measurements and the separate spatial-density trial are documented in [density-performance-notes.md](density-performance-notes.md).

Read-only diagnoses of all seven adaptive stops and causal probes are recorded in [adaptive-failure-diagnosis.json](adaptive-failure-diagnosis.json) and the density performance notes.
