# Refit folders and catalogue classification

Penumbra's folder tree separates authored refits from disposable automatic output:

| Refit | Folder |
|---|---|
| Manual/curated, including the custom 2B fit | `Aetherform/Refits` |
| Automatic vanilla conversion, local or shared in the catalogue | `Aetherform/AutoRefits/Vanilla` |
| Automatic YAB or Rue conversion | `Aetherform/AutoRefits/YAB` |

These are virtual Penumbra folders. Physical mod directories, identifiers,
collection settings and model files remain in place. Existing managed mods are
recognised by their generated identifiers and moved on the next update. The
upgrade does not delete old folders or files. An output that already contains
manual fits never moves back into AutoRefits when another size uses the automatic
solver. Existing generated models with changed recorded asset hashes are treated
as manual during organisation; their edited bytes are preserved.

YAB and Rue share the source topology family for folder organisation. AF sizes,
body shapes, Hip Dips and Soft Butt remain size options within the mod. Another
source topology family can add its own name without changing the folder layout.

Recipes and catalogue entries support:

```json
"FitKind": "automatic",
"SourceBody": "YAB"
```

`FitKind` is `manual` or `automatic`. Existing recipes default to manual because
the original catalogue contains curated refits. `SourceBody` names the source
topology family, defaulting to Vanilla for vanilla recipes or YAB for family
recipes. Rue aliases YAB in the folder tree. A name cannot contain path separators
or traversal components. These fields are separate from `SourceKind` (the fitting
route) and `Classification` (a garment's solver masks).

For example, author a shared automatic result with:

```text
python tools/custom_fits.py new <catalog> --id <id> --kind vanilla --fit-kind automatic --source-body Vanilla --game-path <path> --source <original.mdl> --mesh <reference.mdl>
```

`--mesh` remains a reference-space replacement, not a finished AF output. Share a
finished automatic MDL through the existing `Baked` entries, pinning the exact
source and native target hashes, size and leg options. It may also use the schema-3
morph format. Classification does not relax matching or checksum validation.
The catalogue index and recipe must agree on kind and topology. Downloads, cached
catalogues and offline restarts retain both fields. Existing source uniqueness
rules still prevent an automatic upload from silently coexisting with/overriding
the curated entry for that same source.
