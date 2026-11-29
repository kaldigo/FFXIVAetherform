# Original point construction and current placement check

This investigation supersedes the interpretation in `chest-point-row-audit.md`: Point004 is not a member of the neighbouring 75% horizontal breast row. Its height cannot be judged by assuming that it should share that row's vertical displacement. No centre-point correction was made.

## Recovered construction

1. `landmark_breast_boundary.py` explicitly listed native edges along the **visible main-bra upper fold**, excluding bows and the buried skin join. C was the visible cleavage/neckline centre; U, O and S were upper outer turn, outer return and lateral attachment. The initial AF counterparts were local 3D closest-point candidates on an offline breast-aligned reference, subsequently stored as native face/barycentric addresses. That initial report says `accepted: false` and describes candidates for visual review; later frozen exports call the resulting junction set agreed/reviewed. These are distinct historical statuses, not evidence of independent anatomical certification.
2. `continuous_breast_side_grid.py` preserved those C/U/O/S anchors at upper columns 0/4/6/8 on each original surface, spacing intervening upper nodes by arc length within each anchor interval. It built connected native triangle-section paths and horizontal construction rows at 25/50/75% of the height range from mean lower-node height to maximum upper-node height. Its final report explicitly says `alignmentUsed: false`: final grid paths were constructed on the original native bodies, preserving the previously obtained landmark addresses.
3. `audit_grid_intersections.py` recovered actual intersections and explicitly declared shared junctions. `export_grid_intersections.py` exported 952 named pairs, with no regular along-line samples. Deduplication retained declared junctions rather than averaging coordinates. Later flap removal omitted Point085/089/094/134, leaving the 948 pairs now used.
4. `wrap_inputs.py`, `repair_flap_free_atlas.py`, the full-body atlas repair and this repository's `transfer_landmarks.py` preserved/rebound those addresses through geometry/topology changes. This preserved material correspondence, not a fresh detection of anatomical or garment features on each new surface.

All 948 current identities trace to the frozen intersection provenance. Replaying their original export addresses agrees with the saved accepted controls to 2.4e-13 mm, and current point addresses agree with the point overlay to 7.1e-10 mm.

## The centre point's actual role

`IntersectionAudit.json` labels Point004 a **declared junction** shared by the left/right upper breast rails and centre columns, including `left.breast.upper.0` / `right.breast.upper.0`. Its original coordinates exactly match boundary landmark C.

Point008 is a crossing of column 1 with the 75% row. Point043 and Point083 are where that construction row meets the upper boundary. Those two crossings terminate the row on either side of C; C is not an additional crossing on that row. The small spacing between those AF crossings follows from C being only 0.637 mm below the original AF row height, while the original vanilla C was about 8.403 mm below its row. This explains the pattern; it does not certify the whole correspondence for every garment.

Original C source Y was 1251.482 mm; its candidate AF counterpart was Y 1251.781 mm, only 0.299 mm higher. The AF counterpart has **zero breast-bone weight** and its aligned-reference and neutral-AF positions are identical in the original landmark report. Therefore, the centre remaining fixed while weighted breast regions differ vertically is consistent with the original procedure. It is not sufficient evidence that AF C is too high.

## Check against current surfaces

| Point004 height | Original | Current | Change |
| --- | ---: | ---: | ---: |
| Vanilla | 1251.482 mm | 1247.333 mm | -4.149 mm |
| AF | 1251.781 mm | 1251.781 mm | unchanged within serialization precision |

The vanilla centre moved during earlier reconstruction/filtering, before the final bra-postprocess-v5 cleanup. That final cleanup changed its depth, not X/Y. AF nipple smoothing did not change this point. On both current meshes the saved point still replays correctly on the surface, but the visible vanilla bra edge used to define C has been removed/smoothed away. Replaying its old material address cannot re-identify that vanished feature.

As a separate construction check, reapplying the old 75% row-height formula to the **current positions of the inherited boundary nodes** gives vanilla row-point residuals up to 3.830 mm and AF residuals up to 0.083 mm. This is a check on inherited layout after deformation, not a newly redetected boundary or a replacement point set. It confirms that the current vanilla controls no longer form the exact horizontal construction row from which they originated.

The appropriate next step is to define/re-identify the intended centre landmark on the cleaned fitting surfaces and assess that pairing with its surrounding boundaries. Automatically lowering AF C by a flank-row displacement would apply a rule the original centre point never had. Actual line distortion in a specific wrap remains untested.

## Reproduction and preservation

Run `audit_point_origins.py`. Outputs under `outputs/point-origin-audit/` include `point-origin-report.json` and `original-point-roles-on-current-meshes.png`. Cyan lines connect the inherited 75% row crossings separately on each side; orange marks C. These lines illustrate point roles, not mesh edges or a freshly reconstructed grid.

Original scripts and assets in the sibling AF repository are read only. No accepted mesh, current point file, or file in `AF-to-Vanilla-Wrap-Ready` was changed. The earlier numeric differences remain correct; the interpretation that C belonged to the flank row is withdrawn.
