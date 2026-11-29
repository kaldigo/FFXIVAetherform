# Direct shared breast-atlas comparison

The user correctly identified that the previous equipment-coverage overlay answered a different question. Absence of native outfit skin triangles does not imply absence of the same breast artwork in the vanilla and Bibo skin images. This comparison corrects that interpretation.

`review_shared_breast_atlas.py` uses the already decoded Bibo Detailed vanilla-layout and Bibo-layout base maps. It applies only the known half-width/mirror conversion to the vanilla image, then compares identical atlas coordinates in the breast region, with AF breast UVs overlaid. It does not require stock bra geometry to carry body-skin UVs in that area and does not use outfit coverage to mask the texture comparison.

The shared breast artwork is present and aligned in the common atlas at this level of inspection. The AF breast footprint covers 5,544 selected triangles and 74,578 texture pixels. Mean absolute RGB byte difference is 2.382/255, with the 95th percentile channel error 7/255. The images are not identical; differences in colour/details remain. These measurements are colour comparisons, not proof of exact anatomical registration or UV-placement accuracy on the cleaned source mesh.

The unrelated centre texture islands visibly differ between the images. They are outside the selected breast UV footprint. That distinction is consistent with the user's intent to rely on shared body regions and let a later wrap interpolate limited extra detail.

The missing task is associating the shared atlas coordinates with any cloth-derived source geometry that does not currently carry body-skin UVs. That is separate from whether the breast image correspondence exists. No such UV assignment, point edit or wrap has been performed here.

Local outputs: `outputs/shared-breast-atlas/shared-breast-texture-overlay.png` and `shared-breast-atlas-report.json`. Reproduce with the existing Python/SciPy environment:

```powershell
C:/Python310/python.exe review_shared_breast_atlas.py
```

The Bibo nude model inspected in the preceding investigation replaces the vanilla smallclothes-slot model with Bibo body geometry. It is not the stock bra/panties mesh with a different texture. This explains why its complete body UVs are useful but do not automatically supply addresses on the stock-derived fitting surface. Existing meshes, point files and wrap-ready files remain unchanged.
