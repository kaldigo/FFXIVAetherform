# Generated Penumbra mod format

The shared publisher is `RefitModLayout` (layout version 2). Both vanilla
refits and standalone source-mod refits use the same presentation:

- Page 0: **Sizes**, with a single-choice **Sizes** dropdown containing only
  actual published refit sizes. There is no Original/debug/revision choice.
- Page 1: **Options**. Group headings remain plain. Every selectable choice
  begins with `[AL] `, including Automatic. Instruction/custom-fit providers
  publish through `AddInstructionGroup`; source option menus are not imported.

Size labels are `<Top Size> | <Bottom Size>`, optionally followed by
` + Hip Dips` and ` + Soft Butt`, in that order. For example:
`Medium | Medium + Hip Dips + Soft Butt`. Bottom A/B/C and Yiggle prefixes
are omitted from display labels. Actual body files, physics variant and source
revision remain part of the internal fit identity. All four Hip Dips/Soft Butt
combinations are separate size entries. A/B/C does not create duplicate entries.

Standalone output identity is now based on the source directory, so successive
AF sizes accumulate in one generated mod. Existing complete sizes are retained.
The plugin switches to an available matching size instead of regenerating it.
Replacing another revision of the same display size checks generated asset
hashes and preserves manually edited assets by declining the replacement.

The selected source appearance is resolved before conversion: priorities,
single/multi selections, combining containers, file/swap conflicts and static
manipulations are retained. Only its supported model bindings are submitted to
conversion. Selected materials/textures and other necessary bindings become
local assets. Inactive source variants and source option menus are excluded.
Selected source IMC masks are frozen into non-selectable IMC data groups;
all-variant and attribute-only behavior is preserved. Source settings and
credit remain internal provenance, not copied user-facing controls.

Source configuration is fixed for a standalone mod's set of sizes. A changed
source selection cannot silently reuse or mix an older appearance. Source mods
are never rewritten. Superseded generated mods are disabled only after the new
output has been configured and enabled; their files remain available.

Legacy vanilla Fit entries can be normalized to Sizes. Their old layout is
archived in metadata; model assets remain in place. Studio retarget sidecars
are updated to the new group/choice names. Size provenance survives subsequent
Studio-writer group updates. Existing higher-priority override protection stays
in place.

Options are supplied by refit instructions/custom-fit data. This change does
not connect an external Aetherloom consumer or invent source toggles. Universal
texture/IMC controls can work across sizes. A custom choice that redirects to a
whole alternate model is currently supported for a single-size mod; publishing
it alongside multiple sizes is rejected until the instruction workflow supplies
a correct size/variant combination mechanism. Independent Penumbra groups must
not redirect a large size to a small-only custom mesh.

`prepare_standard_mod_sources.py` creates checked source overrides for the
isolated plugin build. The active sibling checkout is not modified. The
standalone Build adapter now requires the explicit target size label.

`tools/mod-layout-check` exercises the actual publisher and Studio writer,
including a preview using the tested native 2B model bytes. Fixtures used to
test multiple labels are synthetic storage tests, not additional fitted bodies.
No installed Penumbra mod or live plugin is changed by these checks.
