# Movement conversion trial — 30 November 2026

The first correspondence-based movement trial is experimental. It does not
replace the accepted static fit, AF-density resources, plugin solver, body
physics selection or installed files.

## Existing solver and physics baseline

Read-only inspection used the current local `../FFXIVAetherform` checkout,
including its uncommitted source-reference correction. That checkout was not
modified. `BodyMotionTransfer.cs` samples source/target body motion coefficients
at morph supports; `MotionWeights.cs` converts body influences while locking
channels absent from the source body. Its coefficient objective uses a
provisional 25 mm translation/rotation balance. The corrected vanilla reference
includes the stock underwear, avoiding distant exposed-skin fallback samples.

`SkirtMotionClearance.cs` additionally adjusts skirt movement and clearance
against the selected leg guide. `ThighMotionEnvelope.cs` uses bounded relative
motion (10-degree rotation, 5 mm translation, 2 mm reserve). These are geometry
and skinning constraints, not a simulation of an outfit's actual PHYB chains.

`PhysicsBank.cs` assembles existing body-specific PHYB records. `MotionFile.cs`
preserves the selected records' chain parameters and imports named colliders
with content-derived aliases so unrelated chains keep their own dimensions and
offsets. No arbitrary fitted-garment-to-PHYB shape-retargeting operation was
found in this path. Reports of improved physics after the corrected conversion
are a valuable baseline; they are not evidence that every collider and movement
limit has already been retargeted to an arbitrary new garment shape.

## Implemented body-following trial

`movement_conversion.py` implements a garment-independent numerical core:

- Exact retained body correspondence, without a new nearest-surface lookup.
- Original garment triangles posed before barycentric provenance sampling;
  reconstructed relief is carried separately.
- Body-relative garment motion transported between attachment frames. Common
  rigid motion cancels, and the neutral fitted shape is reproduced.
- Pose-space weight fitting with neighbouring correction coupling. Eligible
  influences come from the authored gear and its actual source/AF anchors;
  unrelated bones cannot be recruited to reduce numerical error.
- UV/material copies of the same original geometry vertex solve together.
- Garment-owned channels are locked; shader influence capacity and byte mass
  are respected. Triangle orientation constraints include byte-sized exchanges
  so successful floating-point fits are not assumed to survive export rounding.

The first runner handles body-following areas only. Unsupported, unknown and
rigid interfaces retain packed authored weights. Cotton has no separate
garment-owned physics channels, so preservation of those channels is covered by
unit tests, not by a Cotton physics experiment. The source body motion guide is
still the saved reconstructed 4x reference; only the gear's pose reference is
evaluated from original native triangles. Neither reference is an animated
replacement for the static fitting resources.

## Cotton result

Run: `outputs/movement-conversion-v4`. Same AF-density topology and positions,
different movement weights. Ten training samples; four held-out poses. Timing
was 49.64 seconds for this one local case, including analysis and diagnostics;
this is not a benchmark for the full set or the runtime plugin.

| Crotch orientation | Retained source weights | Direct AF weights, packed | Converted, packed |
| --- | ---: | ---: | ---: |
| Rest | 0 | 0 | 0 |
| Closed legs, 3 degrees inward each | 0 | 0 | 0 |
| Spread legs, 20 degrees outward each | 6 | 1 | 0 |

The six previously identified rear-underside triangles belong to original
source faces 149 and 220. Their reversals are absent in this converted trial.
This required an orientation constraint: target fitting alone retained the six
and added a neighbouring crotch reversal. Directly copying AF weights also
failed to eliminate every crotch reversal.

Unresolved results are recorded rather than accepted:

- One full-mesh reversal remains outside the crotch in the closed pose (reduced
  face 4506, source face 351, near the lower left leg cut). One remains in the
  spread pose (reduced face 890, source face 119, near the left upper hip).
- Held-out sitting has 110 reversed crotch faces, crouching 45, lunging 41 and
  the held-out hip twist 1. Their unconverted packed controls have 150, 40, 36
  and 0 respectively. These controls do not establish that original low-density
  vanilla would fail: they use the fitted AF-density mesh.
- Sitting target RMS error improves from 7.65 to 2.98 mm, but the overall number
  of reversed faces increases. Lower position error is not movement acceptance.
- Contact closure, penetrations, native game animation and live physics have
  not been validated. No collision-free claim is made.

The original normal maps are applied at unchanged strengths in the matched
rest, closed and spread sheets. Low-rear sheets highlight reversed crotch faces.
No rest geometry, topology, UVs or previously saved input files changed.

## Physics constraints for the next implementation

The new body shape must drive shape-dependent constraints as well as weights.
This is remaining work, not an implemented PHYB rewrite:

1. Keep selected AF body physics as the baseline for the unchanged actual AF
   body. The cleaned fitting envelope is not a replacement physical body.
2. Resolve each garment chain, support and collider attachment in its actual
   bone-local frame. Preserve ownership and the existing rig hierarchy.
3. Recompute support positions, rest clearances and affected collision-envelope
   dimensions against the actual selected AF shape. Avoid uniform scaling of
   every collider or inserting a complete rendered body under the garment.
4. Change rest lengths/angle limits only where the new support geometry requires
   it, distinguishing angular limits from spatial clearances. Preserve mass,
   damping, stiffness, gravity, masks and authored coupling unless a specific
   geometric dependency or simulation result justifies a change.
5. Solve and validate supported cloth and coupled skin/clothing movement, not
   only independent body followers. Reject or flag unresolved constraints.
6. Validate actual game animation and PHYB behaviour separately from controlled
   bone transforms. Cotton alone cannot establish physics-chain correctness.

Six numerical tests cover rigid-frame invariance, representable pose transfer,
frozen rows, owned byte masses, shader capacity, forbidden influence recruitment
and a representable fold surviving byte packing. Passing these tests does not
override the unresolved garment measurements above.
