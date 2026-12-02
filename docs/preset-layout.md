# Presets and plugin configuration

Aetherform uses five Aetherglass pages: Body, Body detail, Physics, Installation
& refits, and Integrations. Each has a distinct shared icon. The fixed footer
contains the preset selector, unapplied-change count, Apply and Discard. The
Aetherglass theme is unchanged. All five pages use the same shared SettingsPage
sections, row dividers, control alignment and responsive spacing. New choice, checkbox-flow, color-pair and footer
controls live in Aetherglass rather than this plugin.

Body combines the former first two body pages into breast size/Buff, butt size,
anatomy, leg modifiers and outfit replacement controls. Body detail contains
a separate style row for each existing race-material group, materials, nail shape and separate finger/toe paint toggles
with two custom colors each. Skeleton and seams remain under Advanced. There is
no dye browser, match toggle, or Customize+ integration.

Add and Copy create staged presets; Remove explicitly asks whether to reassign
their collections to another preset or Disabled. Apply commits staged changes.
Changing presets with dirty state requires Apply, Discard or Cancel. Multiple
collections can use the same preset. Automatic refits can also be disabled per
preset while retaining its body and physics. Existing per-collection choices and named
physics presets migrate into the preset book, retaining the closest available
body options and keeping unrelated Penumbra mods untouched.

A collection set to Disabled has its Aetherform body, automatic refits and AF
physics disabled; previously managed integrations return to their original
collection settings. A physics-only edit changes physics redirects without
rewriting body metadata, rebuilding body meshes, or reloading the body mod.

Body upgrades still use the verified immutable body download and transactional
in-place update. A small embedded extension adds the supplied YAB 4.2.0 Yiggle
hand options and native fingernail/toenail IMC groups. Existing AF body assets
remain byte-for-byte unchanged. `prepare_nail_options.py` rebuilds this extension
from the full YAB PMP. The extension revision is tracked separately from the
upstream body version. Custom colors replace only the two diffuse dye channels
in content-addressed nail material copies. Source materials are preserved.

## Integrations

The Integrations page links an installed mod and enables management per preset.
Actual mod enable/disable and appearance choices live on Body detail; disabling
them hides choices while retaining their values. Aethertuft selects its
`Aetherform / YAS / IVCS skeleton` earring fit when enabled.

Explicitly linking a mod writes `aetherform.integration.json` in its directory:

```json
{
  "Schema": 1,
  "Id": "aetherform.integration.aetherstripe",
  "Instance": "d5c47c5d-0ce4-4fc4-b6c3-3dcedd70c953"
}
```

The other family ID is `aetherform.integration.aethertuft`. The instance UUID
survives renaming. Duplicate copies require explicit linking to identify the intended original.
Linking renews that selected copy’s UUID and keeps saved preset references and
pre-takeover snapshots attached to it.
Enabled state, priority, options and inheritance are captured per collection
before takeover and restored when management is released. Apply rolls back
collection changes and the JSON record if Penumbra rejects an operation.

## Validation

`--preset-layout`, `--body-configuration` and `--body-setup` are headless checks.
`tools/preset-wiring-check` invokes the actual plugin Apply/Discard methods with
simulated Penumbra IPC to verify shared collections, body settings/reload,
physics-only isolation, integration enable/disable and restoration, inherited
settings, rejected-write rollback and independent collection disabling.
`--body-options INPUT.pmp OUTPUT_DIRECTORY` verifies the real body archive,
existing asset hashes, nail controls and generated material variants.

`tools/ui-preview` renders the actual plugin page methods with isolated example
state and the shared Aetherglass OpenGL preview renderer. It never starts the
plugin, connects to Penumbra, or changes user settings. Pass the body PMP, page ID
(`body`, `details`, `physics`, `refits`, `integrations`), capture PNG and optional
`--compact`. This validates layout, not in-game IPC or visual nail behavior.

## Mod-local JSON and page-free body

The installed body has no Penumbra configuration groups or pages. Its catalogue,
preset choices, collection assignments and integration choices are stored in
`aetherform-settings.json` inside the installed body directory. This file can be
updated atomically without rewriting `meta.json` or reloading the body mod.
The plugin config also retains its preset book.

One migration reload removes the old option pages and applied-summary groups.
Ordinary Apply updates the mod-local JSON and collection-scoped redirects using
Penumbra IPC, then redraws affected characters. Body redirects keep the body mod's
priority; physics redirects stay one priority above it. Physics-only edits do
not regenerate body redirects. The plugin restores these redirects on load and
removes them on unload; the installed mod retains the required shared resources.
Automatic refits read the saved catalogue and collection's selected body choices.

Asset upgrades still replace package-owned files transactionally and reload once.
The JSON is included in rollback. Penumbra 1.7.2.1 validates old group-indexed
settings before resizing them, so Aetherform detaches explicit settings across
migration/reload and restores valid selections by name. Inherited collections
remain inherited. Regular settings edits do not take this reload path.

The real-package check verifies all authored model selections, replacement-off
behavior, unchanged source assets, JSON round-tripping and unchanged page-free
metadata. The wiring check verifies file application, refit target discovery,
shared presets, separate body/physics priorities, no-reload Apply and rejected
write rollback. `tools/native-meta-check` can additionally validate the generated
metadata payload against an installed Penumbra DLL without starting the plugin.
