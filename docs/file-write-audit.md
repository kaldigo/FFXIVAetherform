# Runtime file-write audit

Audited the owned C# runtime in `src/` and `solver/` (Aetherform) and `Aetherloom/` (Aetherloom). Build tools, tests and vendored libraries are outside this runtime inventory.

## Publication contract

`Aether.IO.AtomicFile` is the same source in both repositories. It serializes participating threads/processes per normalized target path using a named mutex (bounded wait, abandoned-owner recovery, no lock file), uses unique staging names, reuses identical published bytes, and publishes changed bytes with `File.Replace` (existing target) or create-only `File.Move` (new target). Brief sharing and rename races receive bounded retries. Failed/cancelled writes retain the previous target and clean up their own staging files where possible; a cleanup failure does not mask the original error. Permanent failures retain the original exception and name the target. UTF-8 text remains without a BOM.

New readers may need to retry Windows name-lookup/sharing failures during replacement; already-open readers retain their complete previous snapshot. This does not override permissions, clear read-only attributes or force locks closed.

## Aetherform

| Area | Audited publication paths |
| --- | --- |
| Settings | Plugin profiles; managed-body catalogue and preset records; apply/rollback metadata; preview recovery ledger |
| Appearance and physics | Materials, textures, shaders, generated nails, baked Customise+ models, mixed physics |
| Refitting | Cached models; installed size/choice metadata; editable records; custom recipe/index/ETag caches; garment bindings; diagnostics and inspection reports |
| Body installation/update | Verified downloaded/prepared archives; streamed package-owned file replacement; backup/rollback restoration |
| Standalone publication | Preserve existing/manual content-addressed files; compare published assets; publish complete metadata last |

Body update backup and rollback now use complete staged copies. Required-slot checks, archive path validation, size/checksum verification, mod identity, reload rollback, and manual-edit protection remain in place.

## Aetherloom

| Area | Audited publication paths |
| --- | --- |
| Wardrobe | Local plans, assignments, favourites and folder organisation persisted through `WardrobeWindow.Persist` |
| Ownership | Character ownership snapshot persisted through `WardrobeOwnership.Save` |
| Migration | Create-once pre-local, pre-appearance, pre-location and pre-folder-tree backups |

## Reviewed staging exceptions

These direct writes are deliberately private until completion:

- Body downloads write a unique `.part` file; size and checksum are verified before `AtomicFile.Publish`.
- Runtime bootstrap writes a unique archive and extraction tree; safe paths, archive checksum and manifest hashes are verified before directory publication. The `.ready` marker is inside that private tree.
- Standalone builds write assets into a unique private build tree; the completed manifest is validated before mod publication.
- The analyzed native writer uses a unique temporary file and create-only output publication. An existing result is an error: it must never overwrite an existing/manual model.

No direct C# runtime file writes remain in Aetherloom outside the publication helper.

## Regression coverage

Both projects run the same Windows file-publication checks: unchanged readers, old-reader snapshots after replacement, brief/persistent locks, read-only denial, interrupted streaming, verified staging publication, independent-process and concurrent-thread writers, crashed-owner recovery, checksum rejection, UTF-8 encoding, create-once backups/manual assets, rollback copies and staging cleanup.

Integration checks invoke actual wardrobe persistence and ownership saves, settings apply/rollback, body updates while metadata/models are open, and installed refit layout writes. Existing download corruption/cancellation and body reload-failure rollback tests remain enabled.

`test_file_write_policy.py` rejects new direct runtime writes unless a specific staging site is reviewed and documented. It also rejects stale exceptions. The file-publication tests and policy checks run in the normal build validation.
