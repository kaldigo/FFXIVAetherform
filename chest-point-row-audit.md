# Cleavage point correspondence review

The user noticed that breast-flank AF dots sit consistently below the vanilla dots, while the cleavage does not, and related this to straight garment lines bending between the breasts. A read-only audit confirms a localized inconsistency in the inherited control layout, without establishing the cause of a specific finished refit.

On the upper breast control row, the AF flank points have a median vertical displacement (AF minus vanilla) of **-6.793 mm**. Centre Point004 instead has **+4.448 mm**: a **11.241 mm difference** from the flank median. The AF controls are approximately level around Y 1252 mm; the corresponding vanilla controls run around Y 1258–1259 mm on the flanks but descend to Y 1247.333 mm at Point004. Imposing this correspondence can introduce a localized vertical bend in a feature crossing the centre. The lower three breast rows have much more consistent vertical displacement across the chest.

Nearby Point043 and Point083 span **22.530 mm** in vanilla X but only **1.2275 mm** in AF X. This strongly compresses their transverse spacing in vanilla-to-AF mapping, or expands it in the reverse mapping. Some width change may be appropriate for the differing cleavage geometry; this measurement alone does not prove the two point pairs are anatomically incorrect.

The asymmetry is inherited. The original accepted controls already pair Point004 at vanilla Y 1251.482 with AF Y 1251.781, while the neighbouring flank row is vanilla Y 1259.886 / AF Y 1252.418. The original Point043/083 transverse span is 21.061 mm in vanilla against the same 1.2275 mm in AF. Earlier vanilla reconstruction/filtering moved the centre to Y 1247.333. The final bra-postprocess-v5 cleanup changes the audited point depths but leaves their X/Y coordinates unchanged. AF nipple smoothing leaves these cleavage coordinates unchanged.

Correct barycentric replay, established in the overlay audit, only verifies that each point lies where its saved address specifies. It does not certify correspondence quality. A sensible next experiment is a separate local re-pairing trial for Point004/043/083, guided by surrounding breast rows and meaningful surface locations, followed by line-distortion comparison. Identical world heights or nearest-surface placement alone would not establish a better anatomical map.

No accepted mesh, point selection, or files in `AF-to-Vanilla-Wrap-Ready` were modified. The current wrap inputs retain the relationships described above. A completed wrap using those files should therefore be treated as a diagnostic for these constraints.

Run `audit_chest_point_rows.py` to reproduce the diagnostic. Local outputs under `outputs/chest-point-row-audit/` include `cleavage-row-diagnostic.png`, `chest-point-rows.csv` and `chest-point-row-report.json`. Connecting plotted points illustrates the control layout, not mesh edges or an observed garment line. No deformation solve was run.
