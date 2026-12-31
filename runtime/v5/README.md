# V5 automatic equipment fitting

The testing plugin selects the material worker in `RuntimeRefitService.Generate` for female top, leg, hand and foot models without an authored anchor. The selection contains the assembled AF geometry and optional Customize+ transform. Male and authored fits still use V4. A failed V5 attempt gets a separate diagnostic and a fresh V4 job. Cancellation or running out of memory ends the attempt.

## Data flow

1. `ShapeRefit.Prepare` captures the normalized game mesh, stock references and selection. `MaterialRefit.Prepare` adds the visibility masks, limb coverage, equipment parents, and rig data to the private job. The assembly contains the Python modules and the x64 query helper. Building it requires the Visual Studio x64 C++ tools. Testers use the existing pinned AF runtime.
2. `worker.py` prepares the AF fitting surface and shared slot boundaries. `scene.py` reads native topology, skin attachments and the original movement field. The selected material and support zones drive reconstruction and the generated garment weights in `early_sheet.py`.
3. `independent.py` emits the native packet. The writer checks its weights and the decoded model, including the visibility bands for gloves and boots. Missing skin draws come from the same AF chart. The optional layer alternate and final race conversion run on the saved geometry path shared with V4.

The game worker does not run the offline animation suite. Its log records the time spent in each major stage and whether a checkpoint was used. End-to-end measurements must also include startup, native writing, layer export, race conversion and saving.

## Reuse and validation

The final gear cache and the V5 stage cache operate independently. `stage_cache.py` checks the content of the source, visibility and analysis inputs before reusing analysis. Changes to the body, rig or Customize+ transforms require new geometry. A hit on a movement checkpoint still passes through the native model writer. Keep the stage dependency lists current when moving code between stages. Checkpoints are local to the plugin configuration and trimmed to 384 MiB.

The testing workflow runs `tests/test_testing_material.py`. For a local game-file check, build `tools/material-worker-check/Check.csproj` and pass the extracted plugin folder, installed refit runtime folder, game sqpack folder, capture list and a new output directory. Each capture is a JSON object in an array with `name`, `model` (including slot suffix), `layout`, `race`, `mask`, `body`, `source`, `originals`, `targets` and `expected` (V5, V4 or fallback). Paths refer to local captures. The V4 checks require a body folder under the installed shape generator with its original selection and support data. The optional `audit` flag retains mesh metadata for offline replay. Keep captures and generated game assets out of source control.
