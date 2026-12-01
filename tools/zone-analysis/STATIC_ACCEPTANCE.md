# Static zone-refit acceptance

The general prototype now uses one coupled, finite-surface clearance operator after the source support solve and orientation-safe shell alignment. The preceding, separate infinite-plane repair stages are not used by this path. Published runtime files and installed plugin packages are unchanged.

## What changed

- Native UV aliases that address a common source seam and a common AF edge/vertex now receive one geometric correspondence. Per-face AF texture coordinates remain on their own charts. Unrelated or remote addresses still fail reconciliation.
- Verified opposing-shell evidence is used throughout the fitting stages. Shell alignment is locally limited when it would reverse a source-facing face; exact controls remain fixed. This repaired the three static Hesychast reversals.
- Clearance uses finite triangle footprints and geometric surface planes. Smooth shading normals cannot establish a collision plane. Fully buried panels are found through source-order deficits even when triangle edges do not intersect.
- Actual intersections and finite-order deficits expand the local repair region. The final operator can continue discovering contacts for up to 24 rounds, rather than stopping while new contacts are still being found. Stationary primal conflicts stop without being declared converged.
- Source support frames are recorded by the support solve. Orientation gates use those frames, local carrier frames or the body-derived source field, as appropriate. A distorted initial body transfer is retained as a diagnostic, not used as the orientation authority.

## Final gates

`zone_final_acceptance.py` checks source-facing orientation, collapsed faces, finite layer order, independent penetrations and support solvability. `audit_finished_set.py` independently rereads the exports and also verifies original trusted anchors, clothing UVs, topology, native/source attributes, weights and fresh geometry normals.

Raw contact pairs remain recorded. Boundary-only point/edge touches are distinguished from penetration through a finite triangle. Opposing shell exceptions require original geometry/rig/material evidence and a local native footprint; unrelated folds of the same zones remain eligible for repair.

Source model costs remain explicitly uncalibrated diagnostic preferences. The old 15% uncertain-area cutoff was not a validated geometry criterion. Support readiness now checks that all cells solve and that sparse supports have an explicit proper orientation frame. This does not claim that geometric analysis can prove material stiffness or a mechanical fastening.

Deferred contacts require an explicit policy file with the exact native-face pairs and original source hash. No garment identity is used by the solver to grant an exception. The current test policy records only the two resting Cotton Smalls contacts the user previously deferred; it cannot excuse a newly introduced region. The deferred 2B and movement work remain separate.

## Saved verification

Resources and audits are under `E:/Projects/FFXIV Dalamud Setup/Aetherform Refit Tool/outputs/remaining-acceptance-v1/`. Final fresh runs are in `orientation-safe-unified`, independent export audits in `verified-final-audit`, and matched before/after renders in `review-final`. Earlier runs and accepted meshes are retained for comparison.

The test set is Ao Dai, Cotton Smalls, Credendum, Etoile, Hesychast, Holy Rainbow, Lunar Envoy, Mistwake, Ruffled Dress and Scorpion. This stage validates static base geometry. It does not publish a runtime package or certify animation/physics conversion or alternate native shapes.
