# Nude Bibo UV channels and matching skin textures

Read-only inspection of the already staged Bibo+ package, local metadata version **3.2.0**, on 29 November 2026. No installed mod, accepted mesh, point file or wrap-ready input changed.

## Model inspection

`inspect_bibo_uv_channels.py` inventories all **75 MDL files** in the staged package, not only their filenames or material options. The existing offline `AssetBridge.dll` decoded all 75 with exact vertex/index stream and metadata round-trip checks. UV vertex declarations, all stored pairs and populated model meshes were inspected directly.

The nude female body meshes use the Bibo skin material. The package does not provide an identified matching nude female body version with a vanilla `_a` skin layout. A male `_a` material appears among the old-NPC contents; it is not a second UV version of the nude female body. Seven groups with matching ordered geometry but different materials were found, all clothing-material variants with the same primary UV values. No matching ordered-geometry group had different primary UVs.

| Representative model | Primary skin UV | Secondary pair |
| --- | --- | --- |
| Nude Small chest | All 7,046 triangles have UV area | 6,854 triangles collapse; only 192 have UV area |
| Type A/B/C Small bottoms | All 6,784 skin triangles have UV area | Constant `(-0.09320068, 1.107421875)` across the skin |

The 192 active secondary-UV chest triangles lie on the upper rear torso (Z approximately -77 to -46 mm), not the breast/cleavage area. The secondary values therefore do not supply a complete vanilla body atlas over the nude chest. Some hand/foot accessory meshes have fully varying secondary coordinates, but that is not proof of a vanilla atlas: a hand accessory example is essentially an affine projection of 3D positions with coordinates spanning roughly -59 to +59. These were not promoted as verified alternate body UV layouts.

An empty smallclothes-material mesh in nude bottoms contains no vertices or UVs. It is not a second mapped body. All of these findings are limited to this staged package; no claim is made about every historical creator resource.

Reproduce:

```powershell
C:/Python310/python.exe inspect_bibo_uv_channels.py prepare
dotnet ../FFXIVAetherform/tools/resolver-representation/bin/Debug/net10.0-windows/AssetBridge.dll outputs/bibo-nude-uv-inspection/decode-inputs.json outputs/bibo-nude-uv-inspection/decoded
C:/Python310/python.exe inspect_bibo_uv_channels.py inspect
```

Detailed local records: `outputs/bibo-nude-uv-inspection/inventory.json`, `decoded/bridge-report.json` and `uv-channel-report.json`. Each model is addressed by its source SHA-256 and actual option references.

## Texture comparison: a separate useful route

The user pointed out that matching Bibo skin artwork in vanilla and AF/Bibo layouts could establish correspondence even without paired UV sets on one mesh. The package's Midlander/Elezen/Miqo Detailed and Smooth groups contain both vanilla-layout and Bibo-layout base and normal maps.

`inspect_bibo_texture_pairs.py` decodes their first mip directly. These base maps are BC7; normals are BC1. Vanilla images are **1024 x 2048**, Bibo images **2048 x 2048**. Both halves and their U-flipped versions were compared at native pixel resolution.

The unflipped **right Bibo half** is the closest colour-image match to vanilla for both options. Full-image RGB mean absolute byte differences are **3.037/255 Detailed** and **2.549/255 Smooth**. Exact decoded RGBA pixel fractions are 33.44% and 54.95%, respectively. The visible main torso/limb skin artwork is closely related, while extra islands and some details differ. These are whole-image diagnostics, including blank space and unmatched extra islands, not a measure of correct surface correspondence.

The files are consequently not identical images, and the same whole-image coordinates cannot be assumed valid for every feature. They nevertheless provide direct evidence for the half-width texture relationship already seen in the UV conversion tool. Matching common skin features across the two layouts is a practical route worth pursuing. Texture versions encode feature locations in their atlases; the model UVs then locate those features on geometry. This does not require the mesh to carry two complete UV sets.

Raw normal-map RGB comparisons were also recorded, but are not used to claim equivalence: different geometry, tangent frames, mirrored-side handling and potentially different authored details must be accounted for when interpreting normal maps.

Run:

```powershell
C:/Python310/python.exe inspect_bibo_texture_pairs.py
```

Local outputs under `outputs/bibo-texture-pair-inspection/` include decoded image copies, `texture-pair-report.json` with source hashes and comparisons, and `bibo-vanilla-skin-texture-comparison.png`. Game-derived models and textures remain outside Git.
