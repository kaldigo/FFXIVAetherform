# Prepared appearances

Aetherform adds prepared options to the installed Penumbra body. All collections share one mod with independent selections and priorities. The Body source group keeps the original resources available for unconverted collections. Prepared selections replace those resources. The mod is installed locally and contains stable, append-only Single selections. Top and bottom are one Body selection. Hands and feet are selected separately. Each nail material carries both of its colour channels. The generated shader masks and palettes stay with the skin materials that reference them. Other skin textures, physics, skeleton, shader, ears and tails have separate groups.

The generated directory is local data. Its preparation index includes local dependency paths. Do not distribute the index. The mod contains no clothing refits. The existing refit system still handles gear, sizes, priority protection and clearance.

An active legacy prepared selection is imported before its separate mod is disabled. Its files stay available for rollback. The original catalogue and its assets are copied into private storage by revision. Aetherloom prepares saved appearances and outfit overrides automatically after migration. Subsequent edits use Save.

Managed refits stay enabled and select a matching size or the empty No fit option. Higher-priority manual overrides remain protected. Library refitting starts enabled for refit-enabled presets on the first upgrade with Aetherloom. You can turn off background generation in Installation & refits.

## Using the builds

- In Aetherloom, right-click Save for a read-only analysis of requests and known options. Save persists edits and prepares changed dependencies. Autosave still protects edits while working. Cancel stops publication of the pending generation. Cached generation work may finish in the background.
- Apply the appearance as usual. An unprepared body request can trigger preparation and retry. Changing an option in an already prepared selection should require only the changed Penumbra settings. Glamourer still applies character and equipment state separately.
- In Aetherform alone, assign a preset to the player collection and use Installation & refits → Prepare assigned appearance. After activation the persistent mod replaces the temporary body and appearance layers for that collection. Existing unprepared collections and unsupported paths retain their compatibility behavior.
- Aetherloom's ordinary release restores a prepared standalone selection if one exists. Detaching on unload leaves the persistent selection enabled. Isolated previews use temporary collections, including for unsaved drafts.

## Validation before distribution

Use a disposable character collection and record existing mod priorities. Test first preparation, restart, unchanged Save, switching between two nail colours with the same hands, paired torso/legs, motion changes, different race layouts, cleared overrides, overlapping overlays, manual higher-priority gear, assignment and zone changes, reset and standalone handoff. Verify an isolated preview cannot change the live collection. Test failure of a staged generation and verify the last selection survives.

Penumbra applies each group separately. A read-back checks settings and a rejected switch attempts to restore previous values. This does not guarantee a single GPU update. Verify live Penumbra rendering and a remote client independently, including a remote client with no Aetherform. A full mod reload is needed for new option definitions. Normal switches should not reload the mod.

The existing generation is retained on disk, including options no longer referenced. This preserves selection indices across collections. No automatic compaction is performed.
