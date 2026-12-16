# JxT shader overlay catalogue

Artwork is by **Juliet / Juliext (JxT)**, credited in the main README and in the
embedded catalogue: <https://ko-fi.com/juliext>.

The supplied fifteen archives provide nineteen selectable designs/layouts:
Dainty Blossom, Yucca Clanmarks, Lóng Tattoo, Hocus Asymmetric, Hocus Symmetric,
Rosebud, X-Bound, X-Bound without the arm line, Tarot, Wolfy Clan Marks, Wolfy
without collarbone marks, Candy Kitsune, Magnolia, Sun Tribe Hrothgals,
Starchild Bibo+, Starchild TBSE, Old World, Astro, and Sun Tribe. Kitty Clan Mark
remains the twentieth design.

All these catalogue entries use the shader method. The original Moon Two-tone,
Moon Muted and Moon Light clan-mark presets are also shader ink fields now.
Their spatial colours are retained; they are not reduced to a single RGB tint.

Corresponding Kitty native face presets now use colour fields recovered from
the original game diffuse, retaining stripe gradients and relative strength.
Sun Dark matches face 2; Sun Light matches faces 3/4; Moon Two-tone matches 101;
Moon Light matches 102/104; Moon Muted matches 103. The unmarked face background
and alpha retain native skin detail instead of the smoothed clanless resource.
Hair/Highlights retain their shader path and marking coverage. Other palette
styles remain recolours; body/Wolfy art and other Bibo overlays are unchanged.
`kitty-native-colour-validation.json` records native source hashes and golden
mark/background samples; CI checks them against the actual shipped palette,
coverage and clean diffuse. These numerical checks remain separate from
in-game visual confirmation.

Traditional file/texture overlays remain supported by the renderer for other
assets that need them.

Fixed colours and extracted palettes paint the sampled diffuse RGB before the
native skin shader squares and shades it. This preserves the source mods'
texture-paint behaviour, skin customization and lipstick instead of multiplying
linear ink into an already shaded diffuse. Hair and Highlights on both face and body use Aetherstripe's linked-colour
calculation as the visual guide. `aetherstripe-reference-validation.json`
records actual reference texture/material hashes and sampled inputs;
`reference/aetherstripe_linked_colour.hlsl` is extracted from its original
shader. GPU regressions compare both implementations with equal colour, skin
and material multipliers. Native skin detail and decal compatibility remain
part of the AF pipeline; in-game lighting is a separate visual check.
Fixed layers compose in their selected order; later fixed ink also covers
earlier Hair/Highlights at its authored coverage. Dynamic colour is composited beneath
decals using their original base and opacity. Generated materials use private
shader names. The vanilla Legacy Tattoo toggle selects a separate body material
with a material-bound decal texture. Materials without layers use disabled defaults
and skip overlay sampling. Decal base/opacity share a float4 input, and the
compiled input declarations are checked to prevent scalar semantic packing
from aliasing opacity with the mirrored face UV. Palette textures store premultiplied RGB and recover
straight ink after sampling so filtering does not introduce transparent black.

`python tools/appearance/test_shader_colours.py` executes the production blend
HLSL on D3D11 WARP: original Clan Marks colours across all opacities, multiple
palette layers, transparent edges, matching face/body highlight tint, unchanged Hair and legacy mode
colour treatment, disabled material defaults and native decal composition.
`refresh_shader.py <catalogue> <native skin.shpk>` updates only the embedded
shader after checking the recorded native source hash. Run `catalogue_parts.py --split` afterwards to register the rebuilt catalogue.


Original colour names remain presets, including Yucca's six choices,
Magnolia Black/White, and the Hrothgal Sun Tribe
Tan/Warm/Natural/Midnight/Moonlight choices. Designs with one original colouring
have an Original preset. Custom exposes up to four independently selectable ink
colours, using the same controls in Aetherform and the native wardrobe contract.
Existing saved single-colour custom choices remain uniform until the user edits
an additional colour. A multicolour design still occupies one of the four overlay
slots on a material.

Both Wolfy layouts share Kitty's palette: Hair, Highlights, Sun Light, Sun Dark,
Moon Two-tone, Moon Muted, Moon Light, and Custom. The shared definition keeps
their controls and custom ink defaults aligned. Wolfy's two-tone regions use
Kitty's spatial arrangement with a whole-mark colour vote; its original source
palette is retained as provenance rather than exposed as separate controls.

The Overlays page shows selected layers. Choose Add overlay, select a design,
then choose its colour preset or edit its custom ink colours. Layers can be
reordered or removed; removing one retains its saved colour choices. Only active
layers are shown. The page uses Aetherloom-style outlined cards, flat rows, a
searchable add picker, custom swatches and compact layer-action icons. There is
no Enable toggle; the navigation icon is a distinct stack of layers.
See [the rendered UI review](overlays/README.md).

Aetherloom can read definitions and effective selected rows through
`GetAppearanceOverlayCatalogue.V1(string stateJson)`. `OverlayLists` capability
advertises support for the flat wardrobe key `appearance:overlay-order`, whose
string value is a JSON array of selected IDs. This is a complete list replacement,
including when empty; disabled selected rows remain in the array. The wardrobe
catalogue responses also retain those disabled rows, independently of
the native editor's active-only list. Removing a row excludes it from the response
while retaining its saved colour history.
Existing `appearance:overlay:<id>:enabled/color/custom` keys continue to work, and
`custom:1` onwards store additional inks when `MultiColorOverlays` is advertised.
Duplicates and unavailable selected entries are rejected through the normal IPC
error boundary. Removed designs can retain inactive colour history. Catalogue
reads use a copied preset and never apply live scopes or preview collections.

Coverage is selected automatically from the active material's diffuse layout.
Known material layouts also support custom skins with private diffuse paths.
Supplied Bibo, Gen2 and TBSE layouts are kept distinct. Scales, fur, skin finish,
normal maps and roughness remain properties of the selected skin/material.

The authoring pipeline uses transparent cutouts where available, black/white
artwork pairs where supplied, and clean-skin separation for baked textures.
Opaque legacy cutouts receive a matched clean-skin reference before separation.
Presets retain full RGB ink fields; Custom uses separately recolourable ink
regions. Colour mipmaps are alpha-weighted to avoid dark outlines, while coverage
mask channels are averaged independently. The converted authoring grid is 2048;
the converter also accepts a 4096 resolution for a higher-resolution rebuild.
AFI2/AFR2/AFM2 fields use lossless zlib compression, so unused presets do not
expand to full uncompressed image arrays in the installation cache.

Source files are read without installing or modifying the supplied archives.
`appearance.json` records source SHA-256 values and author attribution.
`artifacts/overlay-expansion/conversion-report.json` records extraction methods,
layouts and colour labels for review. The AF release source comparison is
restricted to Bibo body UVs (plus Kitty
face marks checked separately). Gen2/TBSE source layouts are outside that
release scope. `overlay-source-validation.json` records the Bibo comparisons
against all fifteen original archives; Wolfy retains only the shared Kitty
colours. `audit_source_colours.py` defaults to this Bibo scope and checks
original cutouts or recomposed painted textures, plus sampled production HLSL.

Artifact checks verify conversion math,
independent custom regions, mipmaps, compressed fields, all asset hashes and
D3D11 WARP shader creation, including Hrothgar variants. In-game visual QA remains
necessary; these checks do not establish native render acceptance.

Shader catalogue validation also requires material resource group 2 for all
overlay texture declarations. WARP alone accepts a shader with unbound texture
metadata, which can colour the whole skin from unrelated view-dependent data.

To rebuild from a prepared base appearance catalogue and the original archives:

```powershell
python tools/appearance/expand_catalogue.py --inputs "D:/User/Downloads" --catalogue assets/appearance.zip --bibo "D:/Games/Mods/Penumbra/Bibo+" --scratch artifacts/overlay-expansion --shader "../Kitty Clan Marks/source/shader/sm5/shpk/skin.shpk"
python tools/appearance/normalize_ink_channels.py assets/appearance.zip artifacts/overlay-expansion --bibo "D:/Games/Mods/Penumbra/Bibo+"
python tools/appearance/share_clan_palette.py assets/appearance.zip artifacts/overlay-expansion "../Kitty Clan Marks/source/shader/sm5/shpk/skin.shpk"
python tools/appearance/compact_overlay_assets.py assets/appearance.zip
python tools/appearance/catalogue_parts.py --split
python tools/appearance/check_catalogue.py assets/appearance.zip
python -m unittest discover -s tests -p test_overlay_catalogue.py -v
```

Python needs NumPy, Pillow and the repository's texture converter dependencies.
After a fresh checkout, run `python tools/appearance/catalogue_parts.py` before
building. CI performs this automatically. The tracked parts and complete archive
are verified by SHA-256; the generated ZIP is ignored by Git.
The first expansion saves its base catalogue in the scratch directory and keeps
per-design conversion checkpoints. Use a fresh scratch directory when changing
the prepared base. No plugin release or feed change is performed by these tools.
