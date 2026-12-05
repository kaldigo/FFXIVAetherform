# Aetherform wardrobe API v1

This API is included in testing 0.4.0.63. It is not present in the existing main/stable build. Invoke every endpoint on the framework thread. Aetherform remains responsible for describing and resolving body/refit settings; consumers must not enable arbitrary refit mods themselves.

| Endpoint | Arguments | Result |
| --- | --- | --- |
| `Aetherform.GetWardrobeOptions.V1` | string appearance JSON, uint item ID (0 for appearance controls) | JSON containing `Status`, `Revision`, `Settings`; gear results also report `RefitReady` |
| `Aetherform.ApplyWardrobeContext.V1` | string context, int actor index, string appearance JSON, string gear JSON | Empty string on success, otherwise an error message |
| `Aetherform.ReleaseWardrobeContext.V1` | string context | Action; releases only that context's temporary state |

Appearance JSON is a flat dictionary of opaque setting keys to string values. Each setting definition contains `Key`, `Label`, `Group`, `Kind`, `Value`, `Choices`, `Enabled` and optional `Race`. Kinds are Choice, Toggle (true/false strings) and Color (#RRGGBB). Preserve choice identities; strip the internal [AL] prefix only from displayed labels. `$race` supplies the intended race for integration compatibility. Do not persist it as a user option.

Gear JSON maps game item IDs to dictionaries of opaque setting keys and string values. Definitions can be discovered from source/planned refit metadata before a compatible size is finished. A finished mesh is not required to save the settings. Single-choice instruction groups remain single selections; Multi/IMC choices remain toggles. Source-based identities keep pending selections attached to copied refits. Missing definitions must not cause a consumer to erase previously saved options.

Only two contexts are accepted: `Aetherloom.Live` for actor 0, and `Aetherloom.Preview` for Aetherloom's owned CharaView actor 447. The preview context copies effective enabled mod settings into an isolated temporary collection, resolves the requested body/nails/integrations and adds compatible completed refits. It does not generate a refit or change permanent collection settings. The live context uses temporary overrides and can be released back to the user's underlying settings.

Compatibility includes the requested body shape, size, existing output files and protected manual overrides. Wardrobe activation does not change Aetherform's ordinary equipped-item generation or permanent refit activation policy. Metadata discovery runs in the background and changes `Revision` when the catalogue changes. Consumers should refresh capability data and refresh the preview after a revision change.

Release the preview context when closing or surrendering the native preview slot, including zoning/party-portrait pauses. Release live state when resetting or changing characters. The new integration still requires in-game verification of temporary collection assignment and native redraw, including different races and body sizes. Passing a build or fixture render does not establish those native acceptance results.

Preview source is the effective collection of actor 0, including inherited and temporary mod settings, not Penumbra's selected/current or default collection. Renew the preview context every 1.5 seconds while its actor is in use. Unrenewed preview contexts expire after eight seconds and the provider checks cleanup every two seconds. Exact created temporary IDs are recorded in `wardrobe-preview-collections.json` in Aetherform's configuration directory before use. Successful cleanup removes their records and deletes an empty journal; failed deletions remain for retry and recovery on reload. Cleanup never enumerates user collections or deletes by name. No persistent collection assignment is created.

Testing .63 corrects the collection creation IPC return to `(int, Guid)`. An untyped `object` is JSON-converted by Dalamud and is not a boxed ITuple. Source snapshots now index candidate paths off-thread and resolve them through Penumbra.ResolvePaths against the character's effective collection, including unworn equipment and all option containers. Current actor resources and aggregate metadata are included. Preview collections use AddTemporaryMod resource overrides; normal installed-mod settings are unsupported on Penumbra temporary collections. Resource priorities are retained, and managed body/refit choices are projected as resource data. Successful setup logs source/target IDs and redirect counts at information level.

Restart the game once when upgrading from .61/.62: earlier response decoding could discard freshly created IDs before they reached the cleanup journal. Those collections are memory-only and cannot be safely targeted by the new exact-ID journal. New creations are typed, journalled and cleaned; a CollectionMissing deletion response clears a stale journal entry after restart.
