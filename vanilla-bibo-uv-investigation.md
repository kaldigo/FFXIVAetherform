# Vanilla / AF-Bibo UV comparison and existing conversions

Read-only investigation on 29 November 2026, requested before pursuing new landmark registration. Existing fitting meshes, points and wrap-ready copies remain unchanged.

## Local UV evidence

AF's native top material is `/mt_c0201b0001_bibo.mtrl`. The original vanilla skin material is `/mt_c0201b0001_a.mtrl`; the smallclothes use separate equipment materials. The fitted AF copy retains the native AF UVs.

The retained vanilla native skin faces use a mirrored/repeating layout. Reducing repeated U tiles for inspection and splitting the two geometric body sides into half-width mirrored/non-mirrored U regions brings much of that layout into the AF/Bibo atlas. This is not an arbitrary surface registration: it is an explicit coordinate transform with the body side as an additional input. At the centre/seams, the correct face-side and UV occurrence matter.

For a diagnostic normalized tile, with `u` reduced modulo 1, the comparison uses:

```text
positive-X face: u' = 0.5 + 0.5*u
other face:      u' = 0.5 - 0.5*u
v' = v
```

The actual conversion tool described below preserves an additional U-tile offset. Our picture intentionally reduces repetition to a single tile and is not a replacement game UV export.

`compare_vanilla_bibo_uv.py` renders retained native vanilla skin UVs, current AF UVs and their unfolded overlay. Native source identity is used to select the 1,250 retained skin faces; 254 smallclothes faces and 28 generated faces are excluded. This avoids treating clothing texture coordinates as body-skin coordinates. The picture shows native skin coverage only, so holes under vanilla underwear are expected.

At 781 inherited landmarks supported by native vanilla skin, the normalized UV-coordinate distance after unfolding has median 0.00204, p95 0.01005 and maximum 0.17151. The eight largest differences occur around the arms despite close world positions; UV seam/island occurrences need inspection before treating those as usable constraints. These distances compare the existing point pairs, not a ground-truth anatomical mapping, and are not world-space errors. The other 167 points have cloth/generated source provenance and are not included.

For the reconstructed chest in particular, a saved UV under the bra can be a clothing UV, while rebuilt triangles can interpolate prior working-surface charts. Those values cannot be interpreted as Bibo-compatible skin coordinates merely because they exist on the cleaned fitting mesh. The exposed-skin conversion is promising evidence, but does not yet provide a complete UV correspondence over the filled breast/crotch regions.

Local outputs: `outputs/vanilla-bibo-uv-review/vanilla-af-bibo-uv-comparison.png`, `uv-comparison-report.json` and `uv-landmark-diagnostics.npz`. UV transform and anti-diagonal edge-rendering checks pass. Run with the existing Python/SciPy environment:

```powershell
C:/Python310/python.exe compare_vanilla_bibo_uv.py
```

## Existing work found

**Sevii's Asymmetrical Vanilla Gear (Bibo)** remaps vanilla gear skin for Bibo textures. Its [public source](https://github.com/Sevii77/ffxiv_uv_asymetrizer/blob/master/src/main.rs) implements the half-width side-dependent U transform, preserves the repeated tile offset, and adjusts tangent direction/handedness on the mirrored side. It changes the skin UV/material arrangement rather than fitting body geometry. This is a concrete reusable mapping rule, not merely a finished texture. Source file blob observed: `fb6f73165ba0861e81ae09e0c2607bcf40c85a96`. The [author's mod page](https://www.xivmodarchive.com/modid/157688) describes its application to vanilla body, leg, hand and foot gear.

**Bibo skin on vanilla layouts already exists.** The [Bibo+ Skin Installer author page](https://www.xivmodarchive.com/modid/42752) lists versions for vanilla/Gen2 material A and Bibo material `bibo`, and says these texture families are included in Bibo itself. The standalone installer is marked obsolete/partially Dawntrail functional, so it is evidence of the conversion work rather than a recommendation to install that legacy package. The [current Bibo+ author page](https://www.xivmodarchive.com/modid/29029) explicitly describes its UV layout as based on vanilla, its separate material slots and included creator resources.

**Asymm Vanilla Bodies for Everyone** retained vanilla proportions while remapping skin for asymmetrical textures, with a devkit and Blender conversion tutorial. Its [author page](https://www.xivmodarchive.com/modid/70584) marks it discontinued and points users elsewhere. It is further historical evidence, not a verified current tool for our workflow.

**Bibo+ Vanilla** is a different kind of resource: a Bibo mesh morphed toward vanilla proportions. The [original author](https://www.xivmodarchive.com/modid/31847) included a Max scene with morph targets and described edits focused on breasts/butt/hips. A [Dawntrail repack](https://www.xivmodarchive.com/modid/111563) also exists. This may inform our topology-preserving vanilla-shaped AF reference, but its name does not imply an exact vanilla mesh or exact correspondence.

The investigation establishes vanilla-geometry-to-Bibo-UV conversion and Bibo-style skin textures provided in vanilla-compatible layouts. It does **not** establish a general, exact bidirectional skin/normal-map baker for every body. The UV converter's tangent handling also matters: mirroring a tangent-space normal texture is not equivalent to remapping a colour image.

## Implication for this project

The two UV families are related enough to test the analytic conversion before discarding UV-based correspondence. A useful next read-only test would evaluate its anatomical alignment on exposed chest skin, account for seam/island alternatives, and identify precisely where the fitting body still needs body-skin UV coverage instead of smallclothes UVs. This is a proposed investigation, not an implemented remap of current assets.
