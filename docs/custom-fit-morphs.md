# Finished-fit morphs

Recipe schema 3 adds an optional `Morph` asset to each `Baked` entry. The existing
exact source hash, native target hashes, size and leg-option matching still apply.
`Mesh` is the unchanged finished base MDL; `Morph` uses the same relative path and
SHA-256 asset contract. Both assets participate in download/cache validation.
Recipes containing morphs must use schema 3 so older clients cannot silently
select the unmodified base for a shape option.

The morph asset is gzip-compressed UTF-8 JSON:

```json
{
  "Schema": 1,
  "BaseSha256": "<SHA-256 of the exact finished MDL>",
  "Vertices": [
    {"Mesh": 0, "Index": 42, "DeltaMm": [0, 1, 0], "Rotation": [0, 0, 0, 1]}
  ]
}
```

Indices are native mesh-local vertex indices, including equipment-shape
replacement vertices. Rotations are unit XYZW quaternions transporting the
authored shading frame; its fourth component/handedness is retained. Each vertex
occurs once. There is no implicit shape propagation: authors must include the
replacement rows explicitly. UVs, topology, weights, visibility attributes and
material paths cannot be changed by a morph. Bounds expand conservatively to
cover all output vertices, including equipment replacements.

The baker checks the base hash, finite values, unit rotations, bounds, duplicates
and compressed/decompressed size limits. It applies the asset to a cloned base
after finished-model compatibility validation. The resulting MDL, with the morph
fully baked, is the ordinary generated output used by Penumbra.

Hip Dips, Soft Butt and both together use independent native option states; the
combined native correction is included. They share two existing Medium/Large
base meshes. They preserve the reviewed byte weights. The render review is
approved; in-game fit, animation and physics review remains pending.

Validation commands (with the pinned AetherglassUI dependency available):

```powershell
dotnet build src/Aetherform.csproj -m:1 -p:AetherglassSource=<pinned-ui-path>
dotnet run --project tests/GeometryCheck.csproj -- --custom-fits src/bin/Debug/net10.0-windows
```

The local refit workspace additionally verifies the actual 32 recipe selections,
unchanged protected streams, equipment-shape offsets, malformed sparse assets,
native model readback, and paired skin/cloth seams during rest, spread and sitting.
The test PMP contains the MDLs produced by this same baking path so it can be
tested without installing an experimental plugin. In-game physics is still to be
reviewed. The plugin release and installation feed are published together; the
schema-3 catalog is activated after its immutable assets have been verified.
