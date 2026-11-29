# Shared vanilla / Bibo skin UV coverage

**Scope correction:** this figure measures native equipment skin-triangle coverage, not the presence or alignment of shared skin artwork. It did not answer the user's requested shared-texture coverage test. In particular, its orange breast strip must not be described as missing breast atlas correspondence: breast artwork exists in both supplied skin texture layouts. The later direct comparison under `outputs/shared-breast-atlas/` overlays those images with the AF breast UVs and confirms that region is present. The 90–94% figures below remain geometry-footprint measurements only; they are not percentages of shared texture coverage or of correspondence available from the textures.

Read-only test on 29 November 2026, following the user's proposal to use the shared skin atlas for most correspondence and let the wrap interpolate limited missing detail. No changes to fitting meshes, saved points or wrap-ready inputs.

`review_shared_uv_coverage.py` applies the known side-dependent half-width/mirror conversion to actual native vanilla **skin** UVs. Repeated tiles are reduced to the comparison tile. It then measures their union against the AF fitting mesh's UV footprint. Clothing-material UVs and inferred or newly generated surfaces are not counted as skin evidence.

The same decoded Bibo Detailed skin images used in the preceding texture inspection are also overlaid at 50/50 opacity: vanilla is unfolded as flipped-left plus unflipped-right halves. Stock and outfit skin UV edges are drawn over that common image for visual inspection. Extra texture islands remain visibly different and are not silently treated as matching.

| Available native skin | Covered AF UV footprint | Top UV footprint | Leg UV footprint |
| --- | ---: | ---: | ---: |
| Stock smallclothes exposed skin + tool conversion | 90.03% | 93.43% | 86.26% |
| Add native 2B and Summer Tanga skin | 93.23% | 93.43% | 93.02% |
| Add native Velveteen Coatee skin | 94.02% | 94.93% | 93.02% |

These are 1024² rasterized **UV-area coverage** estimates, not fractions of physical surface area or a certification of anatomical correspondence. Raster edges contribute small errors. The native 2B source's different body shape does not affect this UV-coverage test, but would matter when constructing the eventual spatial correspondence. The sources retain their native UVs; no source garment geometry is copied into the working body.

The overlay's largest remaining upper-body gap is the breast strip covered by the stock bra and not exposed by these particular donors. The lower donors fill substantial extra pelvic coverage, leaving smaller regions and separate genital/detail islands. Hands, feet and heads are not part of the current AF fitting-mesh UV footprint. Further revealing chest garments can be checked specifically against the remaining gap rather than pursuing complete matching of unrelated atlas islands.

The original conversion tool is already used in the cyan baseline as its analytical UV rule; this test does not run its game-file rewriting executable. Green indicates newly covered regions supplied by native outfit skin, and orange indicates AF atlas area without native skin coverage from these sources. A sparse gap can be left to later interpolation, provided surrounding correspondence is assessed; this test has not run that wrap.

Run with the existing Python/SciPy environment:

```powershell
C:/Python310/python.exe review_shared_uv_coverage.py
```

Local outputs under `outputs/shared-uv-coverage/`:

- `shared-uv-coverage.png`: staged coverage comparison.
- `shared-skin-texture-uv-overlay.png`: actual shared skin texture overlay plus native UV wires.
- `coverage-report.json`: source MDL hashes and measured coverage.
- `coverage-masks.npz`: AF target and individual source masks.

Scripts and notes are published; game-derived meshes, textures and rendered artifacts remain local.
