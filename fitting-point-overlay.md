# Vanilla / AF fitting point overlay

The user requested a quick point preparation and visual alignment check after accepting the combined AF fitting surface. `review_fitting_point_overlay.py` prepares copies of the actual mesh/point pairs and overlays the paired material landmarks without moving either mesh or any point.

The comparison uses the latest vanilla 4x bra-postprocess-v5 surface (48,234 vertices / 96,290 triangles) and accepted AF gradual-rear-turn-v3 fitting surface (12,289 vertices / 24,290 triangles). The earlier accepted pre-bra vanilla snapshot remains intact; this comparison does not promote or alter vanilla geometry. Both surfaces are already in the same world millimetres. No alignment, nearest projection or wrap is performed.

All **948 names** match. Points are evaluated from each mesh's own exported triangle indices and barycentric coordinates. They replay against the saved point positions to within **7.1e-10 mm**. Copied point files belong to the copied OBJ with the same prefix; they must not be interchanged between the differently ordered meshes.

| Pair separation | Result |
| --- | ---: |
| Median | 3.826 mm |
| 95th percentile | 13.658 mm |
| Maximum | 28.579 mm |
| Within 5 mm | 588 / 948 |
| Within 10 mm | 813 / 948 |

At full-body scale many paired points visually nearly coincide. Chest and pelvic differences remain visible in close views. The largest gaps are the symmetric outer seat points Point152/Point112, outside the edited central rear bridge. These point offsets alone do not prove either an incorrect correspondence or a surface-fitting error; AF has not yet been wrapped into the vanilla shape.

Outputs under `outputs/fitting-point-overlay-v1/`:

- `full-point-overlay.png`: shared front/rear/side cameras.
- `local-point-overlay.png`: chest front, pelvic rear and underside.
- `Vanilla-Fitting.obj` + `Vanilla-Fitting.points.json`.
- `AF-Fitting.obj` + `AF-Fitting.points.json`.
- `paired-fitting-points.npz`, `point-differences.csv` and `point-overlay-report.json`.

Cyan circles represent vanilla; orange crosses represent AF. Lines connect paired visible points. Visibility is checked against each mesh independently, so differences in silhouette can make one member visible while the other is hidden. The muted geometry is only context for the point comparison. Full numerical results include all 948 pairs regardless of visibility.

`fitting-point-overlay.json` records input/output paths and SHA-256 hashes. Code, notes and that manifest are published; game-derived outputs remain local.

```powershell
C:/Python310/python.exe review_fitting_point_overlay.py
```
