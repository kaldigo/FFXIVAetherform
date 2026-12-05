# Refit queue and body update controls

The Body installer page shows the active refit, per-model/variant detail, and a scrollable list of queued source mods/items. The display follows the existing family-first scheduling and clears after completion or cancellation. Snapshot access is synchronized; manifest inspection and conversion remain on the worker.

Existing-body updates no longer use Penumbra's import API. They retain the installed directory and identifier, back up replaced files, write metadata last, reload the same mod, and restore explicit collection settings by option name, including priority and enabled state. A rejected reload restores the old files and reloads the prior metadata. Fresh installs still use the import API. If duplicate bodies already exist, detection prefers the body enabled in the selected collection. This change does not remove existing duplicates.

The verified release archive remains intact in the download cache. A separate install package removes None from Chest, Legs, Hands and Feet for both Smallclothes and Emperor's groups. Existing valid defaults are retained; old None selections migrate to the new group's default. Body 0.3.1 installations with old selector lists offer an in-place options update without requiring a replacement remote body release. The authoring tool also omits None from future YAS body packages. Newer body versions are not downgraded solely to migrate options.

Validation: plugin build succeeds with no warnings; `dotnet run --project tests/GeometryCheck.csproj -c Release -- --body-setup` covers version/cache behavior, required selectors, single-directory update, identity/assets, rollback, unsafe archive paths, fresh import preparation and queue lifecycle. Four testing-package checks pass. Preparing the real pinned 0.3.1 body verified eight required selectors and byte-identical contents for all 189 non-metadata assets.

No live installation was performed during offline validation. Penumbra reload/collection restoration and the rendered UI still need in-game verification. Any subsequent testing release must preserve stable feed fields and register the candidate in the central DalamudPlugins installation feed.
