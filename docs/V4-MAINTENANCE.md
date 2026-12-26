# V4 maintenance and testing 0.4.0.139

V4 enters maintenance with this testing candidate. Keep V5 design experiments separate. Prioritize reproducible regressions, correctness, compatibility and measured performance fixes in V4.

## Movement and joins

The AF female body bakes Customize+ shape into the mesh. MotionBinding moves the local reference translations of the AF skeleton while preserving its rotations, scales, names and hierarchy. It uses the source rig for the selected race. Shared coincident centres stay together when most of the group is unchanged. Clothing weights are calibrated in wearer space after the skirt pass, before the layer alternatives are saved. The worker returns byte weights and palette indices only. Only the AF-managed base skeleton is rewritten, in a separate cached file.

Female automatic and library refits include gloves and footwear. Match actual stock skin openings at the wrist, both sleeve cuts, ankle and both boot cuts. An ornamental hem or a closed boot with no skin loop does not qualify as a shared skin join.

## Regression checks

Verify matching joint positions and byte weights on both sides of each shared skin join. Include mismatched profiles, held poses, running, sitting, Phut Hon and Balletic. Compare both cloth and skin contacts, folds and distortion separately. Keep shared-pose controls and compare final saved models. Watch for translation tracks overriding adjusted pivots, live physics, custom skeleton overrides, and motion on layered bottoms. Offline animation samples cannot establish the live-game result.

Keep the plugin identity and stable channel unchanged. The solver fingerprint changes for this update. An unrelated plugin version bump alone must not change the fingerprint.
