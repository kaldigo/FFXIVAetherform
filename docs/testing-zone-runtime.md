# Generic testing zone runtime — 0.4.0.47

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
