# V4 garment relationships and movement

## Ownership

The analysis in runtime_v4 resolves zones, carriers, nested assemblies and rigid shells on the original garment. v4_relationships stores those identities and ranks support relationships once in source space. A sheet ID is stable across tessellation. A vertex index is local to one topology.

- Adaptive reconstruction checks that the source sheets agree and shares the original drape candidates across the strict reverse retry. The refined support check can still reject an incomplete layer. Rejected pairs cannot qualify for joint weight correction.
- Drape, attachment transport, overlap and contacts use the accepted groups. The direction of a drape link depends on usable coverage. The direction of a motion link depends on support. Opposite directions can describe one pair. A shared driver alone cannot override a separate waist attachment.
- Simplification operates within a native face. It retains corner lineage and keeps seams, skin joins, waist and reverse copies protected. Movement resolves support on retained faces through their native addresses. Old vertex indices never survive a topology change.
- The 5 mm AF deadzone and native falloff remain in v4_movement. Supported panels retain their own existing falloff. This work leaves adaptive garment topology in place. It does not transplant AF triangles onto the clothing.
- The final clearance buffer still checks fixed groups, skin distance, layer intersections and orientation. The export records only eligible follower addresses and barycentric coordinates on their chosen host. The writer's emitted face order maps those physical groups to packed vertices and their UV copies. The skirt solver consumes these addresses only when sampling the solved correction field. This prevents a small lining patch from changing the global solve. It preserves each row's original waist and hem taper. Independent palettes have separate solve columns. Cross-draw links retain their export weights.
- A clean exterior audit bypasses the contact graph. Residual patching only maps zones when a crossing or orientation flag remains. Weight export avoids a second packing operation for unchanged rows and skips geodesic interpolation where a direct sample fully replaces it.

## Regression checks

Keep three scopes separate. Check source correspondence on the analysis sets. Check saved geometry, native readback and timing on individual fits. Check posed output after all packed weight updates with the other equipped pieces visible. Static flags cannot measure movement.

Compare the equipped result with vanilla, .110, the current testing family and the frozen experiment on a fixed target. Report signed layer reversals, projected exterior exposure, contact length and static flags separately. Use the ordinary bank and dance stress test independently. A saved model exceeding 30 minutes fails the audit.

The runtime module list includes the relationship module and the UV skin module. The packaged resolver fingerprint covers the changed modules. Verify the loaded versions before distribution.
