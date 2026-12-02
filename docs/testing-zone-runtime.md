# Generic testing zone runtime — 0.4.0.45

The testing plugin connects the source-zone analyzer and optimized static refit
to the existing native model writer. Each incoming native model is inspected at
runtime, including its geometry, weights, materials, submeshes and alternate
shape addresses. Every runtime request uses fresh source analysis, neutral 1x
reconstruction, support/carrier deformation and coupled layer clearance.
There is no model whitelist, analysis index or saved garment input requirement.
No legacy polygon behavior labels drive these fits.
The selected AF body builds the request atlas, including the existing fitting
surface cleanup. Higher densities remain authoring-only.

Native reduction retains original feature lines, material/UV domains, submesh
and alternate-shape lineage. The existing native writer converts movement and
extends the analyzed deformation to alternate shapes. Static zone acceptance,
reduction validation and native read-back must pass. Racial source coordinates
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
bodies provide common correspondence, subdivision samples and shading normals
across independently refitted items. The native cut offset relative to the cleaned
wrapping body is retained, instead of zeroed: removing it made a waist valley
despite matching edge positions. Garment-specific reconstruction offsets at the
cut are replaced by this common native shape, with centreline symmetry retained.
The surrounding skin strip uses the original bodies' shared smooth surface and
retains native garment deviations, avoiding independent scaffold slopes at the
join. On the swimsuit's 48 boundary segments, median geometric bend decreased
from 22.38 to 6.03 degrees (maximum 75.26 to 19.58 degrees).
Authored offsets away from those cuts remain.

Validation: 91 zone unit checks, four runtime route/receipt checks, native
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

Build the runtime with `tools/build_generic_runtime.py`, using the pinned
portable dependency bundle and shared body correspondence.
`tools/test_refit_runtime_package.py` verifies the archive hashes, Python source,
absence of gear registrations and isolated imports after relocation. The plugin descriptor
pins its immutable testing-runtime release asset by SHA-256. Testing publication
does not update the Aetherform main branch or its stable release manifest.
