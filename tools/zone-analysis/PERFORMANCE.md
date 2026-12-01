# Refit optimisation

The optimisation keeps the accepted 1x density and static geometric gates. Source geometry, native lineage, weights, clothing UVs and trusted UV anchors remain protected.

- `garment_zones.evaluate_partition` reuses boundary/model measurements for an identical source face set within one analysis. Those measurements do not depend on partition numbering. The cache ends with that analysis; no garment-specific saved result is needed for the speedup.
- `zone_layers.build_layer_context` measures immutable source skin/carrier relationships once per refit. Current surface normals, finite footprints and inequalities are still rebuilt from each changing candidate. The source shell operator is reused. Context validation rejects another source or analysis.
- Source shell detection is shared between alignment and clearance. Repeated clothing-contact queries for the identical candidate object are reused within one clearance pass.
- When the existing correction space already allows three orthonormal directions per free vertex, Cartesian coordinates represent that same full XYZ space without dense rotated energy blocks. Partial normal-only or tied-shell spaces retain their original basis.
- The convex solver uses over-relaxed ADMM and a growing constraint working set. Every full inequality is checked after each solve; violated omitted rows are added. A bounded fallback solves the full system. Acceptance tolerances and final full-surface checks remain unchanged.

`benchmark_full_pipeline.py` measures serial fresh source analysis, 1x density/reconstruction, static fitting, internal checks and diagnostic exports. It starts from existing extracted native snapshots/material assets and shared body references. It does not include game asset extraction, movement conversion or native mod packaging.

Results, source snapshots, independent audits and reproduction scripts are saved under `E:/Projects/FFXIV Dalamud Setup/Aetherform Refit Tool/outputs/performance-optimisation-v1/`. See `index.html` and `summary.json`. The controlled before/after Etoile test uses the archived pre-optimisation engine with the same inputs, worker count and density. Ruffled Dress and Credendum also have same-prepared-input old/new solver controls to separate numerical differences from fresh-analysis differences against older archived fits.

Tests cover cache equivalence across changing target footprints, wrong-source context rejection, working-set discovery of a previously satisfied inequality, source-facing orientation guards and the existing source/shell/attachment counterexamples. The before-code snapshot and all previously accepted resources remain intact. No runtime package was published by this optimisation.
