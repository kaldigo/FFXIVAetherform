# Aetherform

The local appearance integration adds native clan marks, traditional/shader
overlay infrastructure and scoped Miqo’te tails/replacement ears. See
[implementation status and validation](docs/appearance.md) for current support,
the remaining vanilla-ear work, and in-game QA requirements.

A Dalamud plugin for installing the Aetherform body and building physics presets in Penumbra. Open **/aetherform**. The installer and preset builder use the AetherglassUI window shell and controls.

## Overlay artwork credits

Tattoo and clan-mark artwork is by **Juliet / Juliext (JxT)**:
[ko-fi.com/juliext](https://ko-fi.com/juliext). Aetherform adapts the supplied
Dainty Blossom, Yucca Clanmarks, Lóng, Hocus, Rosebud, X-Bound, Tarot, Wolfy Clan
Marks, Candy Kitsune, Magnolia, Sun Tribe (including Hrothgals), Starchild,
Old World and Astro designs, alongside the original Kitty Clan Marks used by
Aetherstripe. Original artwork and designs remain credited to their creator;
Aetherform provides the overlay conversion and integration.

See [the shader overlay catalogue](docs/overlay-catalogue.md) for supported
designs, preserved colour presets and independent custom ink colours.

## Install through Dalamud

In Dalamud custom plugin repositories, add https://raw.githubusercontent.com/kaldigo/DalamudPlugins/main/pluginmaster.json. Open /xlplugins, search for Aetherform and install it. Select a collection and choose **Install body**. The plugin downloads Aetherform.pmp from the body release, verifies its SHA-256, and imports it into Penumbra. The download is cached in %APPDATA%/XIVLauncher/pluginConfigs/Aetherform/payload. The original physics controls work from the plugin alone.

The physics configurator includes Tiramisu2 motion sources by Amatiramisu. Choose a chest style and variation, then select height, collision, butt, belly, thighs, genitals, ears and tail independently. All choices are available immediately after installing the plugin.

On the testing branch, body 0.3.1 uses YAS only and transfers YAS Tre breast weights to AF Small/Medium (including Buff), retaining YAB torso influence proportions. The installer compares the installed body version with the plugin's body release and offers **Update body to 0.3.1** for older copies. The existing body stays usable during preparation. Body models are downloaded separately from the `body-testing-0.3.1` release, never bundled in the testing plugin ZIP; cached downloads are verified by size and SHA-256 before reuse. Complete Penumbra's import prompt to replace the earlier body. Explicit collection settings are restored by option name; non-YAS choices move to their Yiggle counterparts, and skeleton Off moves to Animation/General Usage. The body no longer offers non-Yiggle variants or a skeleton Off option.

## Development bundle

Extract the entire plugin ZIP to a dedicated folder. In Dalamud settings, open **Experimental**, add the extracted folder to **Dev Plugin Locations**, then load **Aetherform** under **Dev Tools → Installed Dev Plugins**. Load Penumbra.

1. Open **/aetherform**, go to **Installation & refits**, choose the initial collection and **Install body**. Complete any import prompt in Penumbra. Older installed bodies update in place automatically.
2. Configure **Body**, **Body detail**, **Overlays** and **Physics**. On **Overlays**, add a layer, select its design and choose a colour preset or custom ink colours. The footer preset selector and **Apply / Discard** are available from every page.
3. Add, copy or remove presets on **Installation & refits**. Assign a preset or **Disabled** to each collection; multiple collections can share one preset. Apply updates the assigned collections and redraws their characters.
4. Link compatible Aetherstripe/Aethertuft mods on **Integrations** to manage them per preset. Their actual enabled state and appearance choices are on **Body detail**.

The generated body has no Penumbra settings pages. Its catalogue and choices are stored in `aetherform-settings.json` inside the body mod; ordinary Apply updates that JSON and collection redirects without reloading the body.

See [preset behavior, integration identities and validation](docs/preset-layout.md).

The body ships with its own default physics. Custom presets resolve to one complete physics file per supported race at one priority above the body. The plugin assembles the selected simulators at runtime from 31 embedded sources. The catalog comes from the Aetherform physics bank with its reduced ear bounce and V1 tail. The pinned Proteus solver libraries are in vendor/proteus. Body assets are staged separately.

## Automatic refits on equip

When Aetherform supplies both the selected chest and legs in your character’s effective collection, the plugin fits vanilla tops, bottoms, gloves and shoes as you wear them. Assign a preset on **Installation & refits** to enable automatic refits for that collection. The target models come from the **Smallclothes** options, including the leg modifiers. Tops and bottoms bind to the embedded vanilla-to-AF map. **Cloth Detail 2** splits each triangle on a supported flexible equipment panel into four, interpolates its UVs and skinning weights, smooths the refit displacement and checks vertices and triangle interiors against the drawn skin in the rest pose. All supported panels in a garment share a bounded displacement field. The solver keeps vanilla waist attachments at the compatible body join, and distinguishes authored interior geometry from exterior cloth during clearance. The pass preserves original skin triangles and rigid single-bone islands. Meshes with active shape-replacement tables, unsupported vertex layouts, or a vertex count beyond the MDL limit retain their existing fit. Earlier editable fits remain available. Gloves and shoes keep their hand and foot shapes.

Generated models appear under **Aetherform → AutoRefits → Vanilla** in Penumbra. Each garment has its own mod with a Proteus Fit group, a separate option per target preset, and a Proteus/bodyretarget.json record. Choose the garment in Proteus to edit its fitted model. Previous outfit-cache files are reused on equip. The generated mod is enabled temporarily for the active collection at the lowest signed priority. Handmade model replacements win. Save upstream Proteus corrections as separate mods above the handmade fits. The local cache is separated by source and target under **refits/Vanilla/Aetherform**. Generated files are cached for reuse with the same shape and game version. The plugin watches the local player and leaves unsupported races, model layouts, and unrelated model replacements alone.

Skirt-driven regions automatically reconcile their body influences against the source body and the final AF skin. The skirt's own animation weights and sewn boundaries stay fixed. A sampled local clearance pass accounts for additional relative thigh movement introduced by the conversion, preserving shape offsets and preventing reversed triangles. This uses a bounded thigh-motion model rather than playing back a particular idle. Both vanilla and family conversions use it, with separate cache revisions so earlier fits regenerate. Generation runs in the background and completed fits are cached.

When an outfit retains its own skin geometry, that skin receives the same body-motion weight conversion as its clothing. This keeps authored contacts such as bra edges and visible breast skin moving together on the AF rig while preserving their fitted neutral geometry.

Vanilla motion conversion samples the stock bra and briefs as well as exposed skin. These are motion references for covered areas, keeping breast and hip samples on their actual source surface. AF targets and YAB/Rue body references continue to use skin surfaces. See [the motion-reference investigation](docs/vanilla-motion-reference.md).

Weight conversion preserves the clothing's authored influence format. Four-influence clothing stays within the four weights its shader reads, including the skirt-motion pass; only body skin is automatically widened to eight influences. This prevents unread weight mass from pulling clothing into spikes in game.

Standalone exports with fewer model variants run first. Each complete mod activates before the next export starts, so completed fits do not wait for unrelated bulk conversions. Size options with the same compatible candidates reuse their source selection and completed geometry; glove and shoe protection remains specific to each requested model.

A generated fit placed above the configured automatic refit priority is treated as a manual override. Its enabled state, selected option and priority are left to the user, including when a family refit covers the same item. The same threshold applies to standalone AF copies. At the automatic priority or below, fits continue to follow the selected body.

Custom fit recipes on the separate `custom-fits` branch can supply reference-space vertex/weight rules, extensively edited replacement meshes, and selectable variants. The resolver downloads only encountered items in the background, caches verified data for offline use, and includes recipe revisions in affected fit caches. Original mod options and tabs remain intact. Curated/manual catalogue fits are stored under **Aetherform → Refits**, separately from automatic output. Shared automatic results carry their classification and source topology in the catalogue. Existing managed mods migrate in place, retaining IDs, assets and collection settings. See [refit storage](docs/refit-storage.md) and [authoring custom fits](docs/custom-fits.md).

YAB and Rue gear prefers verified direct topology correspondence to the selected AF body, then chooses the closest compatible size within that route. UV correspondence remains a fallback when no compatible direct candidate exists. Family conversions run before vanilla refits. Clothing is adaptively refined to the target body density in the source pose before fitting, so newly added vertices follow the body deformation. Authored source vertices, sewn skin boundaries, shape controls, UVs and visibility groups are preserved through refinement; hand and foot vertices remain protected. Compatible adjacent bodies can be discovered through shared topology. Gloves and shoes retain their authored hand or foot while the arm or leg portion is refitted. A standalone copy preserves the source mod's tabs and page names, option groups and ordering, combining flags, metadata edits, textures, materials and preview images. Every supported clothing model variant is converted, including inactive options, so changing styles or accessories does not require the original mod to remain enabled. The AF copy receives the current option selections and source priority. Only after the complete copy is registered and enabled does Aetherform disable the source in the current collection. Conversion failure leaves the source enabled; an activation failure restores the prior enabled mods. Other collections and the original files are unchanged. Completed exports retain user edits, and a changed AF shape or source revision generates a separate copy. Automatic YAB/Rue fits appear under **Aetherform → AutoRefits → YAB**, separately from vanilla automatic refits. Existing generated family fits are moved into this folder when discovered. Their cache is stored separately under `refits/YAB-Rue/Aetherform`. Model file swaps that cannot be converted are declined before switching mods.

## Build

Requires Windows, .NET 10, Python 3, and the Dalamud API 15 development assemblies. Clone [AetherglassUI](https://github.com/kaldigo/FFXIV-AetherglassUI) into a sibling directory named AetherglassUI and check out revision 3a566f2e80b4c9cdd4ec4bf78b74402c57b031af.

From this repository, run:

    dotnet build src/Aetherform.csproj -c Release
    python tools/prepare.py "path/to/Aetherform v0.1.6.pmp" "path/to/Aetherform Physics v0.2.0.zip" payload
    python tools/package.py out/Aetherform.zip

The last two steps require local copies of the indicated Aetherform inputs, including the derived YAB+, Tre and Tiramisu assets. Packaging checks the body file references, the packaged defaults, and every area selection across all eight supported race paths. The resulting ZIP includes AetherglassUI and both payloads.


## Rebuilding the map

Maintainers run the following command with Python, NumPy and opencv-python. Supply the unmodified female Midlander vanilla smallclothes models and the AF Yiggle Medium chest and Yiggle Medium B leg models. The tool applies Hip Dips and Soft Butt to the reference legs before baking. It reads the primary skin mesh from each MDL.

    python tools/bake_vanilla_af.py VANILLA_TOP.mdl VANILLA_LEGS.mdl AF_TOP.mdl AF_LEGS.mdl solver/VanillaAF.map.gz

Commit the resulting map. The release builds embed that file in Proteus.Refit.dll. They do not invoke or package the maintainer tool.


Runtime fitting now selects the analyzed 1x solver when a source-hash-matched
construction analysis is available, with native export performed inside the
plugin. Other gear uses the existing solver with the updated paired-body map.
The analyzed engine is a versioned, SHA-256-checked optional runtime download;
no separately installed Python, Node or .NET SDK is required. The existing
solver remains usable during preparation and offline. The bundled analysis
catalog currently covers seven source models. Higher density remains an offline
custom-refit workflow.

Generated gear mods use the shared Sizes/Options layout described in
[the mod-format contract](docs/penumbra-mod-format.md). Source appearance is
resolved without cloning all source option menus. Hip Dips and Soft Butt remain
part of fitted-size identity; [AL] marks selectable instruction/custom-fit choices.
