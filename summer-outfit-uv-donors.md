# Requested summer, Socialite and Viera skin UV donors

29 November 2026. Read-only native-model investigation for the existing cleaned vanilla / AF fitting meshes. **2B is excluded** from this candidate donor set. The user's earlier wrap-style top was identified as **Summer Sunset Beach Cover-up**, not the Coatee. Neither 2B nor the Coatee is included in these results.

## Inputs and verification

The local game item census identifies:

| Item | Item ID | Set / variant | Model race |
| --- | ---: | --- | --- |
| Lunar Summer Halter | 2982 | 49 / 5 | female Midlander c0201 |
| Lunar Summer Tanga | 3295 | 49 / 5 | female Midlander c0201 |
| Summer Sunset Beach Cover-up | 36833 | 6137 / 1 | female Midlander c0201 |
| Far Eastern Socialite's Dress | 23009 | 6066 / 1 | female Midlander c0201 |
| Far Eastern Socialite's Skirt | 23011 | 6066 / 1 | female Midlander c0201 |
| Viera Chestwrap | 25208 | 581 / 1 | female Viera c1801 |
| Viera Pantalettes | 25210 | 581 / 1 | female Viera c1801 |

All these item masks are 1023 in the census. Models were extracted directly from the installed native game archives into separate outputs, then losslessly decoded by the existing AssetBridge. All seven passed vertex/index stream and metadata round-trip checks. Only body-skin material triangles are used; clothing UVs are excluded. Viera uses `/mt_c1801b0001_a.mtrl`; other inputs use `/mt_c0201b0001_a.mtrl`. Viera stays in its native race-specific geometry, without scaling or altering the working reference.

The Lunar Summer Tanga uses the same set-49 MDL already inspected as Black Summer Tanga: SHA-256 `819a6f39fd1a219c204cb4bed159dcb8600ce4a8c907685498d0d366c2d1531c`. The colour/material variant is different, not the model geometry. This is reuse of known evidence rather than a new independent mesh.

## Do the UVs help when geometry differs?

Yes, within the shared exposed regions tested. Native stock-skin triangle centroids were located in each donor's unfolded UV triangles, without a spatial nearest-point selection or fitting. This yields pairs with exactly the same atlas coordinate whose 3D positions can differ. It does not assume garment-owned skin must be geometrically identical to stock.

| Donor skin | Skin triangles | Shared stock UV samples | Median 3D difference | Maximum 3D difference |
| --- | ---: | ---: | ---: | ---: |
| Lunar Halter | 830 | 624 | <0.001 mm | 8.096 mm |
| Lunar Tanga | 522 | 126 | 1.914 mm | 9.312 mm |
| Sunset Cover-up | 332 | 160 | <0.001 mm | 9.022 mm |
| Socialite Dress | 476 | 358 | <0.001 mm | 5.118 mm |
| Socialite Skirt | 450 | 88 | 1.379 mm | 9.305 mm |
| Viera Chestwrap | 408 | 296 | 1.170 mm | 8.884 mm |
| Viera Pantalettes | 566 | 112 | 1.570 mm | 11.254 mm |

Top comparisons are restricted to stock samples above Y 1100 mm; lower comparisons above Y 810 mm. Sample sets differ with outfit coverage, so the table is not a ranking on identical samples. Many upper-body samples match essentially exactly, but 118 Halter and 50 Sunset shared samples differ by more than 1 mm. These are native-stock comparisons, not a validation of every cleaned cloth-derived vertex or of anatomical placement under hidden areas. Seams and overlaps still need explicit interpretation.

The evidence supports using UV coordinates as correspondence information while preserving the cleaned fitting geometry, rather than copying the donor's shape. Viera's numbers also include its race-specific shape differences.

## Additional UV addresses

The texture atlas already contains the breast artwork. The following percentages concern the availability of native skin-triangle UV addresses, **not missing artwork**:

| Combined sources | AF UV footprint addressed | Top | Legs |
| --- | ---: | ---: | ---: |
| Stock skin + known UV conversion | 90.03% | 93.43% | 86.26% |
| Add Lunar Summer Set | 93.18% | 96.64% | 89.35% |
| Add Summer Sunset Cover-up | 93.51% | 97.27% | 89.35% |
| Add Socialite Dress/Skirt | 94.25% | 97.49% | 90.65% |
| Add Viera Chestwrap/Pantalettes | 95.12% | 97.56% | 92.41% |

Lunar Halter supplies the broadest additional breast skin of these donors; Sunset contributes centre/inner chest evidence. Socialite Skirt and Viera Pantalettes supply hip-region UVs. Viera Chestwrap adds a small further upper-body increment in this combined order, though it also provides useful independent overlapping observations. Contributions overlap and depend on ordering. The masks are raster UV-area estimates at 1024², not percentages of physical surface area or proof of exact registration.

## Outputs and reproduction

`review_outfit_skin_uv_donors.py` writes under `outputs/summer-uv-review/`:

- `requested-donor-uv-texture-overlay.png`: each requested donor's actual skin UVs over the Bibo skin image.
- `requested-skin-uv-coverage.png`: individual and combined address availability; orange denotes absent skin triangles, not absent texture artwork.
- `summer-chest-same-uv-geometry-comparison.png`: stock/donor points at identical UV positions, against the current reference for context.
- `requested-donor-report.json`: native source hashes, coverage, shared-UV sample differences and examples.
- `requested-donor-uv-arrays.npz`: retained native skin triangle coordinates and unfolded UVs.

`tools/ExtractNativeUvSources` extracts explicitly supplied native game paths to a local output folder, records SHA-256 receipts and writes an AssetBridge input manifest. It refuses to overwrite differing existing extracts. The model snapshots and receipts are under `native/`, `decoded/`, `native-extra/`, `decoded-extra/`.

```powershell
C:/Python310/python.exe review_outfit_skin_uv_donors.py
```

Use the established Python/SciPy dependency path. No UV assignment to the current cleaned body, point replacement, body morph, wrap solve or installed-mod changes were performed. The previous wrap-ready files remain intact.
