# Custom fit catalog

The custom **No.2 Type B Leggings 4x refit** is active for the reviewed AF Yiggle Medium B and Large B targets, with plain, Hip Dips, Soft Butt, and combined options (morph baking requires Aetherform testing 0.4.0.55 or later). The superseded 2B review recipe and its four model revisions have been removed from the current catalog tree. Summer Sunset Beach Cover-up and White Moonfire Happi remain disabled pending their separate corrections.


The `custom-fits` branch is a data-only catalog, separate from plugin releases.
The plugin checks its small `index.json` in the background at startup and at most
every ten minutes, using ETags. It fetches recipes/assets only for encountered
equipment (and models in a standalone source mod being converted). Cached fits
remain usable offline. Invalid downloads retain the last good recipe, including
across restarts. Downloads do not block an ordinary refit. Once a compatible
recipe arrives, only affected managed outputs regenerate. User overrides above
the automatic priority remain protected, including a priority change during a job.

## Two authoring formats

Each plan can contain vertex/weight rules, a complete replacement `.mdl`, or
both. A replacement is a **reference-space garment**, not a finished AF-size
output. Author it in the exact source model's pose, scale, body size and rig.
Its topology may change extensively. Preserve source material paths, option
attributes and equipment shape names; textures and other assets continue to
come from the original mod (or the game). Additional materials/textures and
arbitrary executable scripts are not part of this format.

Every recipe matches one exact source SHA-256, game model path and source kind
(`vanilla` or `family`). Race is part of the game path. A changed source needs a
new recipe/hash. For family default corrections the resolver first chooses the
closest size, then applies a matching recipe and fits the corrected reference
to AF. Explicit custom variants use their authored source size, then refit it;
they do not silently substitute another source for a sculpted reference mesh.

Rules address mesh-local vertex IDs **before subdivision**. `DeltaMm` is an
additive displacement in millimetres. Referenced shape vertices move with their
base vertices and shading is updated. `Weights` replaces a vertex's influences
using bones already in the reference mesh's palette; weights are normalized and
must fit its authored four/eight-influence format. Put rules after a replacement
mesh if their vertex IDs refer to its new topology.

`Default` is the automatically applied correction. `Variants` are complete
alternative plans against the original source, not patches applied after
`Default`. Each has a stable `Id` and a display `Name` (keep names stable too).
For vanilla fits they appear in an additional **Aetherform Custom Fits** tab;
its Automatic option uses the normal/default recipe. For standalone mods they
append to compatible source Single groups without moving original options or
tabs. Default-model/combining variants get additional groups on a custom tab;
existing combining containers and their flag indices remain unchanged. Option
selections survive regeneration. Retired vanilla variants keep their indices
but stop redirecting obsolete geometry.

A vanilla plan may also provide a `Classification` asset in the existing schema.
Its source hash must match the prepared model after reference edits. Without
that, an incompatible old classification is discarded by the standard resolver.

## Catalog layout

```
index.json
recipes/<stable-recipe-id>.json
meshes/<sha256>.mdl
classifications/<sha256>.json
```

An index entry contains `Id`, `GamePath`, `SourceKind`, `SourceHash`, `Recipe`
(relative path) and `Sha256` (recipe file checksum). `Schema` is currently 1.
Recipe and asset checksums pin each conversion to one immutable downloaded
snapshot. Unsupported schemas, ambiguous source entries and unsafe paths are
rejected. Downloads have size limits; partial updates never replace good data.

Example recipe (replace placeholder hashes with real checksums):

```json
{
  "Schema": 1,
  "Id": "example-coat-medium",
  "GamePath": "chara/equipment/e0717/model/c0201e0717_top.mdl",
  "SourceKind": "family",
  "SourceHash": "<64 lowercase hex characters>",
  "Default": {
    "Id": "default", "Name": "Corrected",
    "Edits": [{"Mesh": 1, "Vertices": [100, 101], "DeltaMm": [0, 0, 1]}]
  },
  "Variants": [{
    "Id": "open", "Name": "Open coat",
    "Mesh": {"Path": "meshes/<sha256>.mdl", "Sha256": "<mesh checksum>"},
    "Edits": []
  }]
}
```

## Authoring workflow

Check out the data branch in a separate directory. From the main code checkout:

```
python tools/custom_fits.py new <catalog> --id coat-medium --game-path chara/equipment/e0717/model/c0201e0717_top.mdl --kind family --source <original.mdl> --mesh <edited-reference.mdl>
python tools/custom_fits.py index <catalog>
python tools/custom_fits.py check <catalog>
```

Use `--rules edits.json` for a rules-only recipe, or edit the generated JSON to
add variants. The tool reads the source to calculate its hash; it does not copy
the unedited source into the catalog. Keep recipe and asset updates in the same
commit. The data branch CI verifies its index and checksums. Geometry should
also be checked against the local source using the headless regression harness:
set `customRecipe` and `customAssets` on a local fixture. Never put copyrighted
game source files in test fixtures or use placeholder examples as live entries.

## Finished size-specific fits (schema 2)

A vanilla plan can provide `Baked` entries containing `Chest` (XS, Small, Medium, Large), `Legs` (Medium, Large), exact `LegOptions`, a `Targets` map of `_top` / `_dwn` SHA-256 allowlists, and a checksum-pinned `Mesh` asset. These are finished AF meshes: the resolver selects and validates the matching reviewed result before calling the geometric solver. It never treats them as source reference meshes or fits them twice. Exact source model, native target files and shape flags must match; otherwise the normal reference/rule/automatic path remains available. Genital A/B/C labels do not create separate clothing sizes; explicitly reviewed native file hashes can share an entry. Buff or other unreviewed body/rig files do not match by label alone.

Recipe schema 2 requires Aetherform 0.4.0.37 or later. Schema 1 remains valid for rules and source-reference replacements. Finished meshes currently apply to vanilla item recipes; family source recipes retain the reference-space authoring workflow. The download/cache checks include all finished meshes. A matching item downloads its complete small size set once in the background, preserving offline size changes and retaining the previous verified snapshot if an update fails.

The first catalog entries are White Moonfire Happi and Summer Sunset Beach Cover-up: eight reviewed draped fits each, with Yiggle, Hip Dips and Soft Butt. The default uses the draped fit when compatible; an additional Original automatic fit option keeps the standard resolver available. Static comparison sheets used vanilla legs as a consistent reference; rear clearance was additionally sampled against matching native AF bottoms. Animation testing is separate.

## Approved review sheets

| Garment | Front | Rear | Angled | Rear angled |
|---|---|---|---|---|
| White Moonfire Happi | [View](previews/6092-front.png) | [View](previews/6092-back.png) | [View](previews/6092-three-quarter.png) | [View](previews/6092-rear-three-quarter.png) |
| Summer Sunset Beach Cover-up | [View](previews/6137-front.png) | [View](previews/6137-back.png) | [View](previews/6137-three-quarter.png) | [View](previews/6137-rear-three-quarter.png) |


## No.2 Type B Leggings: custom 4x

This is the rebuilt custom fit, derived from the approved edited garment and AF skin. Medium has 41,054 triangles; Large has 40,996, including clothing and exposed skin. Both use measured native-AF 4x surface density. The old high-resolution authoring meshes are not shipped.

The schema-3 recipe pins the original vanilla source, exact reviewed native body hashes and each of the four Hip Dips/Soft Butt combinations. Six sparse, checksum-pinned morphs reuse the same two plain base MDLs. Aetherform testing 0.4.0.55 or later bakes the selected morph into the generated MDL; older clients retain their last supported recipe. Four current chest selections share each reviewed lower-body fit. The current review targets genital option B; A/C and other unreviewed targets retain the automatic fallback. Aetherform and its YAS/skin materials are required.

The native files retain boot-hiding attribute masks and the original `shp_mom` equipment correction. Skin has eight influence lanes; clothing has four. Pose-space native byte packing keeps the controlled clothing motion difference below 0.9 mm; the stocking join has identical positions and packed weights in both surfaces. Native readback accounts for every selected triangle, UV, normal and packed weight. The 0.4.0.55 baking path verifies all 32 size/chest/option selections and retains exact topology, UVs, byte weights, visibility masks and equipment-shape offsets. Shading frames and conservative bounds follow the morph.

Controlled offline poses and binary checks are complete. **Live in-game animation/physics validation remains pending.** See [.catalog/no2-type-b-4x-receipt.json](.catalog/no2-type-b-4x-receipt.json).

[Native preview](previews/0649-custom-4x.png) · [Medium movement](previews/0649-custom-4x-medium-motion.gif) · [Large movement](previews/0649-custom-4x-large-motion.gif)

[Installable package](https://github.com/kaldigo/FFXIVAetherform/releases/tag/refit-2b-4x-2026.12.02)

## Hip Dips and Soft Butt morph review

The native AF options keep the same weights and joints. The refit retains its approved band-transition weights rather than introducing option-specific reweighting. Hip Dips movement closely matches native AF (maximum incremental difference 0.206 mm). Soft Butt retains the existing lower-butt transition difference: up to 6.387 mm relative to standalone AF in the controlled sitting pose. The shared skin/stocking seam remains closed; the rendered contour is smooth. This is a known comparison limit, and in-game physics remains unverified. See [.catalog/no2-type-b-morph-weight-review.json](.catalog/no2-type-b-morph-weight-review.json).

[Medium option renders](previews/0649-morph-options-medium.png) | [Large option renders](previews/0649-morph-options-large.png)

[Baking-support release](https://github.com/kaldigo/FFXIVAetherform/releases/tag/testing-v0.4.0.55) | [Compact morph archive](https://github.com/kaldigo/FFXIVAetherform/releases/tag/refit-2b-morphs-2026.12.02)

## Manual and automatic refits

The index includes `FitKind` (`manual` or `automatic`) and `SourceBody` (the source topology family). The existing 2B fit is manual/Vanilla. Legacy curated recipes default to manual, preserving their recipe and asset hashes. Aetherform testing 0.4.0.56 or later organises manual outputs under `Aetherform/Refits` and automatic outputs under `Aetherform/AutoRefits/Vanilla` or `Aetherform/AutoRefits/YAB`. Rue shares the YAB topology folder; AF body shape stays in the size options. Existing managed mods migrate in place, and manual classifications are retained so removing automatic outputs does not remove them together.

New shared automatic results can use the same finished `Baked` format and exact source/target checks, marked `FitKind: "automatic"`. The authoring tool supports `--fit-kind automatic --source-body Vanilla` (or `--kind family --source-body YAB`). See [classification and storage details](.catalog/refit-storage.md). This is provenance metadata, separate from garment solver masks.

## Approved upper-hip transition (2026.12.02.3)

The active 2B recipe includes the approved hip transition for both sizes and all four leg-option combinations. The front turn eases into a level side section, with apex positions referenced to vanilla around the waist. Main front/rear openings remain fixed outside the upper-hip transition. Skin, stockings, crotch, UVs, topology, weights and equipment cuts are preserved.

Eight compact morphs now carry the plain and modified results against the same two original base MDLs. All 32 recipe selections and 24 controlled-pose checks passed; exported hip positions match the approved trial within 0.0002 mm. In-game animation/physics review remains pending. This is a data-only update; existing morph-capable clients refresh the catalog automatically (up to ten minutes). The 0.4.0.56 testing plugin also retains its manual folder classification.

[Medium comparison](previews/0649-hip-transition-medium.png) | [Large comparison](previews/0649-hip-transition-large.png) | [Release and optional PMP](https://github.com/kaldigo/FFXIVAetherform/releases/tag/refit-2b-hip-transition-2026.12.02) | [Validation receipt](.catalog/no2-type-b-hip-transition-receipt.json)
