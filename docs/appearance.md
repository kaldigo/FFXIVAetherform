# Native appearance integration

Aetherform embeds its native appearance catalogue in `assets/appearance.zip`.
Artifact and regression checks are separate from in-game visual QA.

Published resources live inside the installed Aetherform Penumbra mod under
`aetherform/generated`, including appearance files, mixed physics and baked
Customise+ bodies. Private configuration caches are working inputs only; their
absolute paths are never published to Penumbra. This allows Lightless/Snowcloak
to index and transfer the resources. Game paths, file bytes and temporary-mod
collection priorities are preserved. If no Aetherform body is installed, native
appearance-only use gets an owned resource mod in the Penumbra directory instead.
Publication is content-addressed and atomic, reuses unchanged files, repairs
missing/damaged files and follows changes to the Penumbra mod directory.

## Implemented

- Overlays offers an add/select layer list with colour presets and custom ink controls. Clan marks and tattoos share this reusable system.
  Coverage comes from the assets; there are no face/body selection controls.
- Four independent shader mask channels allow marks and tattoos to coexist
  with separate colours. The catalogue can add another design without adding
  design-specific controls or changing the shader. Bundled artwork has source
  attribution and hash-verified masks/palettes.
- Shader layers support fixed colours, Hair and Highlights. Material colours
  are linear RGB; custom colour input is sRGB hex. Disabled channels have mode -1.
- Traditional texture/file overlays are supported alongside shader overlays.
  Bundled Moon palettes use shader ink fields.
  Traditional overlays do not offer Custom. Two traditional packs which replace
  the same resource differently are rejected instead of silently hiding a layer;
  combine those textures or convert one design to shader masks.
- In shader mode, generated materials reference `aetherform_skin.shpk`. No new selection redirects
  the game skin shader. For the local player the vanilla Legacy Tattoo flag
  (customization byte 12, bit 7) switches between prepared Skin variants.
  Marked body materials bind the game texture `_stigma.tex` through the private
  `aetherform_legacy.shpk` variant. This uses Bibo UV2 and no user overlay slot.
  Face materials never use the tattoo variant. Run `tools/appearance/build_legacy.py`
  after rebuilding the shader catalogue to regenerate the hash-checked delta.
  Verify face paint, tattoo visibility and remote redraws in game.
- Better Miqo’te tails and replacement ears each select zero or more named
  Penumbra collections, independently of physics. No selections means Off.
  Ear tips remain Off / Highlights per preset. Targets use collection IDs, so
  renames preserve selections. Penumbra controls which players or NPCs use them;
  a selected collection does not need to enable AF's body.
- Live appearance redirects are published to those persistent collections.
  Aetherform never swaps the player's collection, allowing unmodified Proteus to
  read and configure its output normally. Other characters using the same
  collection share its appearance. Use a dedicated character collection for a
  personal appearance. Only owned preview actors use temporary collections.
- Old Off migrates to no targets, Self to the current player's collection and
  Everyone to the existing collections. Offline Self migration waits for a valid
  player collection. New collections are not automatically selected. Deleted
  targets stay visible as unavailable until explicitly removed. Old owned Self
  snapshot IDs are cleaned up using their exact-ID journal.
- The 256 supported hair/face replacements are rebuilt from source-verified game
  files using copy/literal recipes. No complete original hair or face models are
  packaged. Custom model overrides are skipped; changed game originals reject the
  build. Generated models are content-addressed and hash-verified.
  Native ear sections also have their index-buffer triangles degenerated using
  source-verified ranges across every LOD. Zero submesh draw counts alone leave
  native fur drawable when the renderer draws the whole mesh. Only those hidden
  native-ear index bytes change; hair, added ears, rigging and hat attributes stay intact.

Standalone Aethertuft/Aetherstripe linking and management are retired. Native
appearance settings remain on Body detail and Overlays. Applying a preset or
wardrobe state never changes either standalone mod. Old saved choices and
snapshots are retained only as recovery data; they are not applied automatically.

## Still to implement and verify

- The new inner-ear tufts on vanilla ears, and Highlights tips on vanilla ears.
  These are not exposed as working options. `tools/appearance-models` inspects
  the native `atr_top` ear sections for that prototype. The vanilla face sections
  use skin materials while hair sections use hair materials; they need separate
  treatment and native headgear visibility must be retained.
- Structural earring deformation merging for replacement ears. The pack
  deliberately contains no `human.pbd` replacement, so current skeleton/hand
  deformation data is retained and replacement-ear earring placement is pending.
- Self while logging in/out, external collection reassignment, GPose and Loom
  previews, other plugins' temporary actor collections, and redraw cleanup.
  Everyone currently installs on known persistent Penumbra collections; it does
  not take over another plugin's temporary actor collection.
- Actual appearance of skin finish, lipstick, overlapping masks and coloured
  marks on body variants. D3D11 shader creation is an artifact check, not visual QA.

## Catalogue authoring

### Aetherloom wardrobe contract

The additive native wardrobe integration is documented in the sibling
`Aetherloom/docs/wardrobe/native-aetherform.md`. Wardrobe V1 signatures are
unchanged. Capability detection and separate global read/apply endpoints keep
plugin-wide tail/ear scopes out of presets and preview requests. Overlays and
Off/Highlights ear-tip colour are per preset. Older saved presets retain the old
global HighlightTips value as a fallback until an explicit preset choice is made.

Native wardrobe previews compose generated resources in the existing owned
temporary collection, using clean source inputs and resolved preview refits.
Live native choices are projected through the owned Self appearance layer.
Neither path changes the saved global scope settings. Unsupported vanilla-ear
features and missing tattoo artwork are not advertised as working options.

`appearance.json` schema 1 contains `Overlays`, native shader parameters,
generated assets, model recipes, and SHA-256 hashes for all referenced files.
Each overlay has a stable `Id`, a `Name`, a default `Method` (Texture=0, Shader=1),
`Colors`, `Masks`, and optional `TextureOptions`. A colour preset is a hex colour,
`Hair`, or `Highlights`. A texture preset maps game paths to package assets.
Texture presets can be retained on a shader-capable design during conversion.

Masks are `AFM1` + little-endian ushort width/height + one byte per pixel.
Designs sharing a material use matching mask dimensions. The first enabled design
uses R, then G, B and A. Mips average each channel independently, without alpha
premultiplication. Layer order follows catalogue order. Capacity is four shader
layers per material and is validated before applying presets.

Models use `AFP1`, a signed little-endian output length, and commands:
0 + int length + int source offset copies bytes; 1 + int length + literal bytes
inserts custom data. Both source and reconstructed model hashes are recorded.
Recipes are specific to supported source content, not arbitrary custom hair.
`HiddenEarRanges` contains verified byte ranges in the reconstructed model index
buffers, and `EarlessHash` identifies the final output after clearing those ranges.
The original reconstruction still matches the accepted Aethertuft model exactly
before this correction. `docs/ear-geometry-validation.json` records every source,
original result and corrected result hash. Regenerate it after rebuilding recipes
with `tools/appearance-models --hidden-ear-ranges`, register the report with
`tools/appearance/harden_ear_geometry.py`, then split the catalogue again. Run
`tools/appearance-check --models assets/appearance.zip RAW_DIRECTORY` to verify
actual generation of all models against the original game files, including exact
preservation of every byte outside the hidden native-ear ranges.

Female hairstyle 115 also needs coverage over the openings at its native ear
roots. Its optional `ScalpPatch` runs after ear removal, and `ScalpHash` identifies
the final model. This patch reuses the surviving hair boundary vertices, UVs,
normals and weights at all three LODs, with the adjacent hair's hat attributes.
`docs/hair-coverage-validation.json` records boundary closure, outward winding,
allowed index/visibility byte changes and 13,750 opaque native-texture samples.
Other hairstyles do not receive this hairstyle-specific patch. To reproduce,
export verified inputs with `tools/appearance-models --scalp-inputs`, then use
`tools/appearance/restore_hair_coverage.py` with those inputs and the original
hair-115 normal texture and TEX converter. No full original model is packaged.

Rebuild with Python/Pillow, .NET 10, Windows D3DCompiler and the accepted local
asset inputs. The raw directory may be a scratch directory; preparation validates
all recipes in the same process before reporting success:

```powershell
python tools/appearance/build_assets.py --tuft "../exports/Aethertuft - 1.2.6.pmp" --stripe "../exports/Aetherstripe/Aetherstripe - 0.1.6.pmp" --clan "../Kitty Clan Marks" --raw artifacts/appearance/raw --game "GAME/game/sqpack" --output assets/appearance.zip
dotnet build src/Aetherform.csproj -c Release -m:1 -p:UseSharedCompilation=false
dotnet run --project tools/appearance-check/Check.csproj -p:UseSharedCompilation=false -- assets/appearance.zip "../Kitty Clan Marks/source/chara/human/c0801/obj/face/f0002/material/mt_c0801f0002_fac_a.mtrl" "../Kitty Clan Marks/source/shader/sm5/shpk/skin.shpk"
dotnet run --project tools/preset-wiring-check/Check.csproj -p:UseSharedCompilation=false -- src/bin/Release/net10.0-windows/Aetherform.dll
```

The source extractor reads only the requested paths from the installed game. The
preparation tool writes workspace/scratch assets and never patches imported mods
or collections. Before any plugin publication, follow the root release rules and
the installation feed repository's checks and live-feed verification.

## Experimental saved skin

In Aetherform, open **Installation & refits** and enable **Bake my saved skin
(experimental)**. Save the library in Aetherloom or save the assigned standalone
preset. Allow preparation to finish. Leave this setting off for the original
shader path. Turn it off and save again to restore shader options after a test.
Existing options stay available and retain their Penumbra indices.

Baking targets the local player's Penumbra collection. Use a dedicated collection
for self. All actors using the same settings see the same prepared textures.
Other collections continue to prepare shader looks. Aetherloom previews use the
shader by default. **Compare baked Aetherloom preview** switches the preview
temporarily for inspection. It does not change the saved rendering preference.

Each baked Skin choice contains the materials and their referenced texture files.
The game continues to render lighting and native decals. Face paint and the
Legacy Tattoo should be checked with the native shader. The overlay renderer
does not add a private shader to that choice. No special sync IPC is required.
Ordinary mod transfer still needs to include every referenced material and map.

The baker uses the original UVs and composites the selected layers at each mip.
Fixed colours use the diffuse map. Hair and Highlights also adjust the skin tint
channel of the normal map. Colour inputs use the game's customization table and
the effective outfit overrides. Runtime colour overrides outside customization
bytes may differ. A stable colour change can require a new preparation.
Unsupported inputs leave the previous prepared selection in place. Check the
preparation message, correct the source or switch back to shader mode.

Output is BGRA8 with mips. A 2048 × 2048 map takes about 21 MiB and linked
colours can require two maps per unique result. Identical content shares files.
Measure first-save time, disk use and transfer size before enabling by default.

### In-game acceptance checks

1. Compare the same actor in both preview modes and saved mode. Inspect mixed
   layers, palette edges, seams, pores, bright and dark skin, disabled highlights,
   face paint and the vanilla tattoo toggle under multiple lights and distances.
2. Save twice. Check that identical saves add no options or files. Switch hair
   overrides, appearance, outfit and back. Check that skin-only changes leave
   the selected fit and geometry alone. Test a colour change outside Aetherloom.
3. Restart and switch collections. Replace a source texture, test a failed
   save and confirm recovery by switching the experimental setting off.
4. Test on a receiver without Aetherform and with an empty sync cache. Verify
   the active materials resolve to ordinary textures and the game skin shader.
   Repeat with Aetherform installed, with a second sync provider, and with rapid
   repeated redraws on both clients. Check for black geometry, a missing head,
   glow, incomplete transfers and stale layers. Record timings and transfer sizes.
