# Aetherform wardrobe API v1

This API is included in testing 0.4.0.65. It is not present in the existing main/stable build. Invoke every endpoint on the framework thread. Aetherform remains responsible for describing and resolving body/refit settings; consumers must not enable arbitrary refit mods themselves.

| Endpoint | Arguments | Result |
| --- | --- | --- |
| `Aetherform.GetWardrobeOptions.V1` | string appearance JSON, uint item ID (0 for appearance controls) | JSON containing `Status`, `Revision`, `Settings`; gear results also report `RefitReady` |
| `Aetherform.ApplyWardrobeContext.V1` | string context, int actor index, string appearance JSON, string gear JSON | Empty string on success, otherwise an error message |
| `Aetherform.ReleaseWardrobeContext.V1` | string context | Action; releases only that context's temporary state |

Appearance JSON is a flat dictionary of opaque setting keys to string values. Each setting definition contains `Key`, `Label`, `Group`, `Kind`, `Value`, `Choices`, `Enabled` and optional `Race`. Kinds are Choice, Toggle (true/false strings) and Color (#RRGGBB). Preserve choice identities; strip the internal [AL] prefix only from displayed labels. `$race` supplies the intended race for integration compatibility. Do not persist it as a user option.

Gear JSON maps game item IDs to dictionaries of opaque setting keys and string values. Definitions can be discovered from source/planned refit metadata before a compatible size is finished. A finished mesh is not required to save the settings. Single-choice instruction groups remain single selections; Multi/IMC choices remain toggles. Source-based identities keep pending selections attached to copied refits. Missing definitions must not cause a consumer to erase previously saved options.

Only two contexts are accepted: `Aetherloom.Live` for actor 0, and `Aetherloom.Preview` for Aetherloom's owned client character (native object index 200–439, unique `Aetherloom Preview` identity). Portrait-only actors 440+ cannot be assigned by Penumbra and are rejected. Ordinary Aetherloom previews do not invoke this context: the consumer sets the cutscene parent to actor 0 and uses the character's assigned collection directly. Only preview-only Aetherform overrides invoke this context, snapshotting effective resolved resources into an isolated temporary collection, resolves the requested body/nails/integrations and adds compatible completed refits. It does not generate a refit or change permanent collection settings. The live context uses temporary overrides and can be released back to the user's underlying settings.

Compatibility includes the requested body shape, size, existing output files and protected manual overrides. Wardrobe activation does not change Aetherform's ordinary equipped-item generation or permanent refit activation policy. Metadata discovery runs in the background and changes `Revision` when the catalogue changes. Consumers should refresh capability data and refresh the preview after a revision change.

Release the preview context when closing or surrendering the native preview slot, including zoning/party-portrait pauses. Release live state when resetting or changing characters. The new integration still requires in-game verification of temporary collection assignment and native redraw, including different races and body sizes. Passing a build or fixture render does not establish those native acceptance results.

Preview source is the effective collection of actor 0, including inherited and temporary mod settings, not Penumbra's selected/current or default collection. Renew the preview context every 1.5 seconds while its actor is in use. Unrenewed preview contexts expire after eight seconds and the provider checks cleanup every two seconds. Exact created temporary IDs are recorded in `wardrobe-preview-collections.json` in Aetherform's configuration directory before use. Successful cleanup removes their records and deletes an empty journal; failed deletions remain for retry and recovery on reload. Cleanup never enumerates user collections or deletes by name. No persistent collection assignment is created.

Testing .63 corrects the collection creation IPC return to `(int, Guid)`. An untyped `object` is JSON-converted by Dalamud and is not a boxed ITuple. Source snapshots now index candidate paths off-thread and resolve them through Penumbra.ResolvePaths against the character's effective collection, including unworn equipment and all option containers. Current actor resources and aggregate metadata are included. Preview collections use AddTemporaryMod resource overrides; normal installed-mod settings are unsupported on Penumbra temporary collections. Resource priorities are retained, and managed body/refit choices are projected as resource data. Successful setup logs source/target IDs and redirect counts at information level.

Restart the game once when upgrading from .61/.62: earlier response decoding could discard freshly created IDs before they reached the cleanup journal. Those collections are memory-only and cannot be safely targeted by the new exact-ID journal. New creations are typed, journalled and cleaned; a CollectionMissing deletion response clears a stale journal entry after restart.

Testing .64 accepts the separately owned client character used by Aetherloom .75. It verifies the preview identity before creating resources, reports the actor and exact assignment error code, and reads the effective collection back after assignment. Consumers must clear the cutscene parent before assigning a temporary override collection, and release the context before deleting their owned actor.

Testing .65 fixes an observed collision between Aetherform's body material and Aetherstripe's Highlights option at `chara/human/c0201/obj/body/b0001/material/v0001/mt_c0201b0001_bibo.mtrl`. Preview body resources now use the source body's configured mod priority, instead of sharing the maximum-priority nail override. Integration resources and higher-priority skins can win normally. Per-owner file layers remain available so disabling an integration reveals the selected body material rather than dropping the path. Generated nail materials remain isolated at high priority. Live context publication is unchanged. Integration logs report choice, priority and winning resource count; actual native visuals still need in-game confirmation.

## Customise+ geometry morph

Testing .80 advertises `CollectionTargets: true`. The appearance globals response
includes `Collections` entries with stable `Id` strings and display `Name` values.
`Tails` and `Ears` are strings encoding JSON arrays of selected collection GUIDs;
an empty array is Off. Apply accepts the same strings, validates IDs, and retains
optimistic revision checks. Consumers should display multi-select collection names
and preserve IDs, including already saved targets that have since been deleted.
The player retains their persistent Penumbra collection. Native live wardrobe
overlays follow that collection, as body choices already do; temporary collections
are reserved for owned preview actors. No Proteus changes are required.

Testing .80 derives the background metadata revision from file contents, in
canonical mod/file order. File timestamps only decide which cached hashes need
refreshing. Rewriting identical managed output must not create a new wardrobe
revision or trigger another appearance collection/redraw cycle.

Testing .79 adds `Session` and `Revision` to the appearance capabilities response.
`Session` changes when Aetherform loads or Penumbra initializes. `Revision` changes
with saved body, nail, overlay and morph selections. A consumer should replay its
last successful live context when either changes, retry unsuccessful application,
and leave an unchanged context alone. Live wardrobe choices override the character's
effective appearance; they do not overwrite Aetherform's saved preset library.
Item ID 0 requests appearance controls, so an empty gear selection must not invoke
the gear-options path with 0 or an unequipped-item sentinel.

`customise:preset` is an additive appearance choice. `none` selects the unchanged
AF body; other opaque identities select saved Customise+ profiles or templates.
The setting's optional `ChoiceLabels` dictionary supplies display names. Older
consumers can continue to read `Choices`; they must preserve the opaque values.
`Aetherform.GetGeometryMorphCatalogue.V1` returns JSON with Version, Status, and
Presets (Id, Name, Revision, Bones). Live and preview contexts use the selected
geometry for the body and refit shape matching; previews do not generate fits.
Live contexts also supply that target to subsequent automatic refits. Imported
values are saved in AF presets and the corresponding fit metadata. Source C+
configuration is read only; AF never enables or disables a C+ profile.

Testing .81 checks the generated morph paths against Penumbra before refit
capture. The former check compared the original AF model with the winning morphed
model and silently declined refitting. Both wardrobe and native selections now
use the same expected generated files for display and refitting; unrelated shared
or racial body overrides still fail the body-ownership gate.

## Retired standalone controls

Aethertuft/Aetherstripe setting definitions and management are removed. Legacy
`integration:aetherform.integration.*` keys in old designs are ignored. Native
tails, ears and overlays remain available. Existing standalone mod settings are
left in their current state; legacy recovery data is retained without replay.
