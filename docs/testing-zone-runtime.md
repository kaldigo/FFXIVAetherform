# Generic testing zone runtime — 0.4.0.47

Declined automatic fits are cached in memory by their shape, source and runtime
revision. They are not a permanent exclusion. The refit queue offers **Retry
declined fits** for the currently applied shape. Reset clears declined results and
the committed snapshot, cancels pending work and prevents an old cancelled solve
from restoring its decline. Retrying runs the same geometry safety checks; it
does not force rejected output into the game or discard existing edited fits.

The testing plugin connects the source-zone analyzer and optimized static refit
to the existing native model writer. Each incoming native model is inspected at
runtime, including its geometry, weights, materials, submeshes and alternate
shape addresses. Every runtime request uses fresh source analysis, neutral 1x
reconstruction, support/carrier deformation and coupled layer clearance.
There is no model whitelist, analysis index or saved garment input requirement.
No legacy polygon behavior labels drive these fits.
The selected AF body builds the request atlas, including the existing fitting
surface cleanup. Higher densities remain authoring-only.

Runtime 1x emission skips simplification entirely. It packs the solved mesh
without collapsing, welding or resampling vertices, preserving material/UV domains,
submesh and alternate-shape lineage. Missing native domains fail explicitly;
the runtime cannot retry through the simplifier. Higher-density authoring retains
its reduction stage. The existing native writer converts movement and
extends the analyzed deformation to alternate shapes. Static zone acceptance,
exact-lineage validation and native read-back must pass. Racial source coordinates
use the existing race-space conversion before inspection and after emission.
The runtime download starts on a request for any model. Missing runtime assets,
invalid inputs or failed acceptance produce an explicit failed fit; they never
call the old solver. Existing installed fits are retained while a new fit fails.

The package includes shared body references and runtime dependencies only, with
no gear meshes, decoded gear textures or source-analysis receipts. Neutral
reconstruction uses the authored geometry normals without decoding textures.
Previously deferred custom-fit and special crotch movement work remains
deferred; static acceptance is not certification of every in-game animation.

Skin corners now all use AF texture addresses, including estimated areas without
donor UV coverage. Native export preserves AF auxiliary UV channels and verifies
every emitted skin UV channel on read-back. AF skin vertex colours also come
from the selected AF body, rather than being overwritten by vanilla shader
inputs; native read-back checks them within their packed-byte precision.
Shared cuts in the original vanilla
bodies provide common correspondence and subdivision samples across independently
refitted items. The selected native AF body supplies the common target surface
and interface shading normals. Native garment deviations are retained separately
from offsets introduced by the cleaned wrapping envelope, with centreline
symmetry retained. Authored offsets away from those cuts remain.

Validation: 106 zone unit checks, six runtime route/lineage checks, native
plugin-worker output for Ruffled Dress and previously unregistered Faire Joi,
an injected worker failure that must not return old-solver output, plus existing
geometry, movement, mod-layout, alternate-shape, clearance, registration and
runtime bootstrap regressions. The worker checks remove global Python/Node/.NET
CLI access and reject unexpected fallback. Existing installed fits are retained;
regenerate them to exercise this version.

The reported bikini, Moonfire Happi and Diadochos models were rebuilt at the
selected Medium / Medium + Hip Dips + Soft Butt settings. All four native exports
passed skin UV read-back with zero error. Both sides of the rebuilt waist have
48 vertices with matching subdivisions: the full segment audit found zero gap,
the checked native seam weights match and normal differences are below 0.000002
degrees. Independent destination-colour comparison on the swimsuit decreased
incorrect skin corners from 8,222 to zero, allowing only byte-packing precision.
These checks do not certify the remaining in-game clipping reports;
regenerated fits still need an in-game review.

## Reconstruction, contacts and shading

Skin interiors are released from false native-vertex and contact-neighborhood
pins, matching the previously released cloth interiors. Seams, attachments,
construction boundaries and genuinely sharp authored profiles stay constrained.
Neutral reconstruction no longer penalizes height changes against the bumpy PN
scaffold. The 1x skin triangle counts are unchanged through native emission.

Independent source sheets retain measured near-contact spacing through the
scaffold, normal integration, layer correction and target transfer. Detection
includes edge interiors and complete host surfaces, so a strap ending inside a
larger cup is not missed by a nearest-boundary search. These are static spacing
constraints, not topology welds or new movement joints. The swimsuit's strap/cup
gap is approximately 0.10 mm before and after reconstruction and transfer.
Nearby body-relative clothing also follows offsets from the actual deformed
garment skin; hanging and carrier-relative zones do not acquire these guides.

The waist revisit uses the selected native AF surface within the shared skin
interface strip, preserving garment deviations from the original native body.
It avoids carrying the vanilla body's offset from the cleaned wrapping envelope
into an unwanted waist contour. All 48 swimsuit boundary samples still agree
with zero segment gap; seam weights match and shading normals agree within
0.000002 degrees. Surrounding broad body-shape matching remains a fitting issue.

Clothing retains its authored shading normals, transported by the inverse
transpose of each reconstructed-source-to-target deformation and smoothed only
within source material/smoothing domains. Skin gets fresh geometric normals.
Native vertex interning includes the requested normal so coincident corners
with different shading cannot be merged accidentally. Tangent frames are rebuilt
by the existing native writer. Recalculating geometric normals on untouched
vanilla swimsuit geometry reproduces its reported dark cup corners: discarding
authored shading caused that artifact. Texture normal maps are not rebaked.

The swimsuit top/bottom, Moonfire Happi and Diadochos bottoms passed native export
and read-back with these corrections at Medium / Medium, Hip Dips and Soft Butt.
Normal-map diagnostic renders use actual source maps at equal unit strength,
not a full reproduction of the game's PBR/material shader. Existing installed
fits and diagnostic reference meshes remain unchanged.

Build the runtime with `tools/build_generic_runtime.py`, using the pinned
portable dependency bundle and shared body correspondence.
`tools/test_refit_runtime_package.py` verifies the archive hashes, Python source,
absence of gear registrations and isolated imports after relocation. The plugin descriptor
pins its immutable testing-runtime release asset by SHA-256. Testing publication
does not update the Aetherform main branch or its stable release manifest.

## Final-vertex movement conversion (testing 0.4.0.48)

Movement conversion now evaluates the final fitted vertices rather than
interpolating conversion results from the original coarse garment corners.
The native payload carries reconstructed source positions and established source
body anchors. The target is the exact selected AF face/barycentric address,
including the actual YAS weights of body 0.3.1. Visible skin uses that body weight
field, preserving separately owned garment mass; body-relative clothing retains
the coefficient conversion. Supported/rigid controls and shared contact weights
remain constrained, and alternate shape vertices use their own authored weights.

Clothing remains limited to four readable influences; skin supports eight.
Interpolated points can combine more garment branches than the shader allows.
Capacity-aware packing retains the strongest branches and their aggregate
garment/body mass split, with reductions reported in the native receipt.
Zero barycentric contributions consume no influence slots. Native vertices that
already fit their format retain their garment influences.

Refitting now captures the effective collection's resolved PBD and skeleton
resources before starting a worker. Their content hashes participate in the
shape/cache revision. A missing redirected file fails explicitly; it does not
silently substitute the vanilla rig. Captured byte arrays are isolated from
worker mutation, and obsolete resource-cache entries are released.

Local checks used the swimsuit top/bottom, Moonfire Happi and Diadochos bottoms
at Medium / Medium, Hip Dips and Soft Butt against the published YAS 0.3.1 body.
All four native exports passed; rest positions, UVs and shading normals were
unchanged. In controlled YAS poses, swimsuit breast-rotation skin motion
difference from its corresponding AF surface fell from p95 0.147 mm to about
0.01 mm. Swimsuit and Diadochos leg-spread p95 differences fell from 2.09/1.29 mm
to 0.13/0.11 mm. These measure reference motion differences, not guaranteed
clothing clearance. Twelve top/bottom racial round-trips over the six other
native female model/skeleton bases retained weights and palettes, with maximum
position error below 0.0005 mm. Live animations, C+ and Havok remain unverified.

### IVCS and YAS source guidance

- [Aleks' YAS guide](https://docs.google.com/document/d/1l7G9gNFdMGjnvxm51zkoqRcC-leiZLrB9JMz62QM3Js/edit)
  identifies Animation/General Usage as the general-purpose rig, distinguishes
  its physics bones from IVCS animation controls, and documents the accompanying
  racial PBD. The current body default is consistent with that guidance.
- [Raykie's IVCS guide](https://docs.google.com/document/d/1yo-ynhqH-gMTN7SQv55x2yzOe_V2II9dSAJE8FnEghE/edit)
  states that ordinary game models and animations remain usable with the extended
  skeleton. Extra motion requires models weighted for the added bones.
- [Kiwi Forma's non-IVCS gear conversion guide](https://docs.google.com/document/d/142KtKsewsGtBjhB_EIVkiKjqoJ-9UXCfyYvf4ql7u9c/edit)
  explicitly retains vanilla garment rigs where added IVCS controls are not needed.
  This supports preserving garment-owned influences rather than replacing them
  all with body weights. No universal vanilla weight preset was established.

The YAS guide separately documents C+ scale inheritance: some added bones need
their parent's scaling applied explicitly, sometimes with swapped axes. It warns
that inconsistent belly scaling or mixing rig types can create waist seams.
That is a configuration consideration, not evidence that a particular reported
seam was caused by C+. No user C+ settings were changed.

Testing 0.4.0.48 packages these changes with a matching updated worker because
the native payload now requires source movement addresses. The immutable .47
assets remain unchanged; existing fits need regeneration to use the new code.

### UV boundary lookup correction (testing 0.4.0.48)

The Summer Top and Trunks exposed a distinction between physical body anchors
and render-chart addresses. A native UV corner could fall just outside the
registered AF boundary and inherit a shared vertex's geometric estimate from
the opposite texture side. Shared waist vertices could also select the upper
body's UV domain for a lower-body face. Export readback alone did not detect
this: it faithfully reproduced the incorrect prepared coordinates.

The binder now recovers small boundary misses in UV space per corner. Recovery
is limited to 0.002 UV units and a quarter of the local UV edge length, excludes
degenerate triangles, and repeats the overlap/ambiguity check at the snapped
boundary. Large holes and ambiguous overlaps remain estimates. At mixed-region
skin faces, the face interior chooses the texture region, avoiding a shared
waist vertex's nearest-surface tie. These render addresses do not create new
geometry pins or change deformation/movement bindings.

Validation is saved outside the repository in
`../.work/summer-uv-boundary-fixed-v2/`: native before/after chart audits,
per-case binding reports, export readbacks, source hashes and a UV-grid preview.
The local pre-fix exports had 31 flagged chest triangles and eight flagged
pelvis triangles; both affected regions have zero after correction. All skin
corners on these two cases now have resolved texture addresses. Native emitted
positions, normals, tangents, weights, bone IDs, colours and secondary UVs are
unchanged. All 110 zone tests pass, including boundary/overlap and waist-region
regressions. Testing 0.4.0.48 includes this correction; existing installed fits
are preserved and need regeneration. Stable and main remain unchanged; in-game
validation is pending.


## Testing 0.4.0.49: completed mapping and broad shaping

Skin geometry and movement now use the completed AF/vanilla surface correspondence,
including donor-covered areas. Source native UV validity no longer discards that
coverage. Physical aliases reconcile on their common AF edge while export retains
per-corner render addresses for texture, tangent and skin shader sampling. The
older authoring binder uses the same implementation.

Authored skin offsets default to off. `runtime/refit/skin-offset-policy.json`
registers source hashes for broad or full retention; it is a shaping policy, not
an analysis whitelist. Holy Rainbow Coatee uses the accepted 30 mm broad field,
retaining the vanilla push-up while filtering fine surface deviations. Broad
shaping measures source-native geometry against our mapped source surface, never
against an unrelated native-body UV layout. A changed/custom source stays off
unless explicitly registered. No 2B exception is enabled.

The accepted skin-relative clothing correction extends coherently across analyzed
body-relative zones, with fixed attachments and hanging zones excluded. Removing
skin offsets also carries the correction through adjoining body-relative cloth,
so shared skin/clothing vertices cannot move in isolation. Exact source joins,
separation, orientation and layer acceptance remain enforced.

The integrated coatee reproduces the accepted prototype exactly (0 mm maximum
position difference), with static geometry acceptance passing. The user's final
visual acceptance supersedes the prototype's provisional ripple warning.
AF skin-patch replacement remains a separate experiment; no additional body skin
is inserted underneath garments. AF/Bibo-compatible skin textures continue to use
the selected body material routing.

Runtime analysis remains universal. `run_refit.plan` already rejects missing zone
configuration and old runtime solver selection; an earlier diagnostic suggestion
that it could silently take the old authoring route was incorrect.


Release regression checks: 128 Python checks plus native geometry, movement,
shape, clearance, registration and bootstrap checks pass. The coatee matches the
accepted trial exactly. Summer Top passes static acceptance and native packed
read-back with 25,764 explicitly addressed skin corners. Summer Trunks retains
one independent skin/strap crossing in this setting; its crossing vertex is
approximately 0.68 mm behind the skin triangle plane. Static acceptance correctly
declines that candidate, preserving an existing installed fit. This is recorded
for the next fitting/skin-patch investigation; no acceptance threshold was relaxed
and no failed candidate was installed. Native bilateral cleft aliases now use
the actual body centre edge for physical correspondence, preserving both render
charts. Existing fits require regeneration for the new release.


## Testing 0.4.0.58: general runtime solver integration

Integrates the frozen v58 runtime baseline and the v59 source-precision contact
correction, preserving the newer testing UI, body configuration and custom-fit
changes. No main/stable promotion. The experimental adaptive continuation growth
is excluded because its slow-tail timings were mixed.

Analysis, density preparation and layer/contact constraints run on every incoming
source. Native item visibility is captured from Item/IMC facts for the equipment
set, rather than a garment registry. Missing native visibility evidence retains
all contacts conservatively. Every native render primitive remains in the output.

Runtime uses neutral reconstruction at 1x and body-distance density allocation,
with an 8x native floor away from the body. Source-native contact history, shared
physical sheets, transported orientation, attachment-edge compatibility and
externally supported cloth continuations are handled consistently. Compiled QP
solves retain verified feasibility and the current numerical backend on the same
problem when needed; this is not the former body-fit handler.

The contact precision correction only exempts intersections entirely confined to
source-proven duplicate corners within their existing float32 uncertainty, before
and after native packing. It does not change global tolerances or add garment
exceptions. Failed candidates remain explicit failures; no partial morph or old
solver output is installed. Small diagnostic receipts survive job-mesh cleanup.

Evidence: the frozen full baseline tested 448 body model/variant cases from 457
requested body item IDs: 447 passed, 442 valid outputs below 300 seconds (98.66%).
Successful cold timings: mean 51.4s, median 29.8s, p95 138.6s, p99 311.6s, maximum
794.2s. Edengrace, the single failure, passed a fresh native pilot in 109.1s after
the general precision correction. This is not a claim of one updated full-set
100% pass. Another 345 non-body items received native integrity/static checks,
not body-refit acceptance. Those checks are excluded from the timing denominator.

The packaged runtime is tested through run_refit, not only the benchmark wrapper.
Live animation/physics and previously unseen garments still require in-game
review. Existing automatic fits require regeneration; saved/custom fits remain.

Waist-supported drapes now use a common deformation derived from the selected
body's mapped waist interface. This includes geometry baked from a Customise+
preset. Adjacent cloth support bands and carried details participate in the
same field; a body-relative waistband cannot retain a competing local driver.
Skin, trusted UV attachments, canonical body cuts and joins to unselected
geometry remain exact. The rule uses source zones and body correspondence,
without an equipped-item pairing or garment registry.

The common driver runs before physical render-copy alignment, transported
orientation and the existing finite clearance checks. It changes no UVs,
topology or movement-conversion policy. Static checks still determine acceptance;
the driver is not a cross-item collision solver or an animation guarantee.
Incremental fits use the same driver at each attempted morph fraction, so
continuation cannot silently restore independent waist support deformation.
The final exterior correction also transports carried-detail offsets in their
parent surface frames, retaining layer separation when a parent rotates.

Release initialization now installs source geometry overrides before selected-body
preparation can import reference_surface. Late initialization fails explicitly.
The unpublished .57 plugin candidate was stopped during this integration review;
its immutable runtime asset remains preserved and is not advertised by the feed.


## V4 refit preview (testing 0.4.0.96)

V4 analyzes each incoming native garment and builds the clearance field from the
selected Aetherform body. Adaptive tessellation, shape-preserving ring fits,
shared drape motion and a bounded contact pass run on the incoming geometry
without a fixture catalogue or per-outfit settings.

The testing worker records exterior cloth and skin crossings, orientation flags,
seam checks and stage times. The acceptance requirement is native mesh
integrity. Invalid geometry, newly collapsed faces, changed matching seam
offsets, unresolved native addresses or a failed model read-back stop export.
If export fails, the existing installed fit is retained.

This preview uses the bounded contact pass. The benchmark's archived
fallbacks, topology overlays and equip-time morph experiments are separate from
this worker. Regenerate an automatic fit to try it. Report the garment, selected
shape and where visible clipping or distortion appears.

## V4 testing 0.4.0.98

The writer checks each changed index and the total native shape table before
publication. It keeps the selected AF skin chart and interpolates its weights
on the UV-cut fitting surface. Only single skin draws matching stock geometry
and UVs are eligible. Existing garment weight handling is unchanged. Review
small openings near sleeve and waistband boundaries in motion.

To build the runtime use the 64-bit CPython 3.10 base with Shapely 2.1.2
installed into python/Lib/site-packages, including the wheel's DLLs and license
files. Use build_generic_runtime.py with --v4-preview and the zone body map.
The plugin supplies stock ring and UV references from the game at fit time.
