# Density and runtime trials, 30 November 2026

The uniform baseline completed all ten outfits at both 2x and 4x using the whole-surface reduced AF fitting-density reference. Accepted body/gear resources were not replaced.

| Work density | Static fits | Mean | Median | Range | Movement returned |
|---|---:|---:|---:|---:|---:|
| 2x | 10/10 | 58.46 s | 51.48 s | 17.05–123.20 s | 4/10 |
| 4x | 10/10 | 118.38 s | 117.18 s | 24.16–248.01 s | 4/10 |

Static time ends at the final AF-density OBJ export: fresh native input preparation, analysis, neutral reconstruction, bindings, refit, cleanup, support routing and reduction are included. Generated garment preparation and fits are not reused. Existing body atlas and source construction evidence are input resources. OS file caches are not flushed. Numerical threads are fixed to one; the desktop remained active and historical-output cleanup ran during part of the uniform study. These are measured file-based prototype timings, not isolated microbenchmarks.

Experimental movement runs afterward. Four returns per density are weighted mesh candidates, not verified game animation/physics or native MDL output. The remaining attempts failed at own-bone mass validation, byte-weight preservation validation or output-slot capacity. Failed movement durations must not be averaged as usable complete-fit runtime. No old-resolver batch was run; the user stopped that separate comparison.

Full timings and mapped front/back/side review: `outputs/proxy-density-ten-v1/summary.json`, `index.html` and `quality-summary.json`. Source material normal maps and strengths are retained in the diagnostic renders. Crossing-pair counts depend on triangulation and do not describe visible penetration depth. Sampled nearest-surface differences require visual review.

## Spatially adaptive prototype

`adaptive_work_density.py` uses native geometry normals, physically pooled texture-normal variation and curved boundary outlines to choose native-face refinement limits. Straight broad panels can use larger edges; curved areas can receive more samples than the uniform baseline. More triangles are acceptable when they improve shape. The goal is appropriate resolution and quality/time balance, not a lower count on every outfit. Native source vertices, face/barycentric lineage, UVs and full bone weight lanes are preserved. Skin/attachment sampling receives protection.

Texture normals guide sample allocation only. The accepted neutral reconstruction still leaves texture detail in final shading. Pooling normal-map samples is a heuristic; it does not guarantee semantic separation of ornament, folds and structural curvature. Coarser armour sampling does not replace explicit shape/rigidity constraints.

Two adaptive sampling tests and the proxy binding/boundary test pass. The isolated Ao Dai pilot reduced working triangles from 275,436 (uniform4x) to 148,200. Its 152.995 s measurement ends at the high-resolution fit, before reduction and movement, and is not directly comparable to the full static endpoint.

User requested the full ten-outfit adaptive trial. `run_adaptive_study.py` runs fresh native inputs with the same existing analysis/constraints and records static and movement endpoints separately. Code hashes are frozen per study. Final reduction retains the full AF-density target where input exceeds it; an already-coarser adaptive mesh is retained without adding triangles merely to reach a uniform count.

The active study is `outputs/adaptive-density-ten-v1`. `review_adaptive_study.py` waits for the timed batch before generating final original/uniform2x/uniform4x/adaptive normal-mapped front/back/side views, wireframes, domain-constrained surface-distance samples and skin/cloth crossing flags. No adaptive result is promoted before review.

## Historical export cleanup

At the user’s request, 509 redundant historical stage OBJ exports were removed, reclaiming 23,242,859,544 bytes. All underlying NPZ meshes, accepted resource bundles, reports/renders and active benchmark outputs were retained. `outputs/historical-export-cleanup.json` is the deletion/retained-mesh manifest; `restore_stage_exports.py` regenerates exports using the usual project Python dependencies. Sample restorations reproduce geometry, UVs, normals and faces exactly; one old file differs only in its comment header.

The first adaptive 2B case failed in the initial transfer clearance/orientation
solve (before final cleanup), after 308.951 s total and 273.349 s in refit.
Its 75,588 working triangles exceed uniform4x's 31,298; that allocation is not
itself a defect. The failure exposes sensitivity of the existing solve to the
sampling. Logs show 12 orientation retry passes repeatedly returning to at most
three faces. Read-only inspection shows each quadratic subproblem starts x/z/u
from zero and starts rho at 2; the current prototype does not warm-start these
successive solves. This is an optimization/robustness avenue to test separately,
not a proven cause or a repair made in this frozen benchmark. The user noted
that repeated checks may indicate a solver weakness. Preserve the failed result
and timing; do not silently substitute the uniform baseline or reopen the
previously deferred outfit-specific crease work.

## Completed adaptive ten-outfit attempt

All ten fresh attempts finished. Three reached final static AF-density export; seven stopped at validation/solver errors. The three static exports hit the same pre-existing authored own-bone-mass movement validation failure as their uniform baselines. No converted movement result was produced in this adaptive batch. The computational code hashes for BOTH studies still match their snapshots; the accepted AF reference hash remains fe3d3415807a10ecb0161bb45bf1e2b7c0d2956e06be30b14cf8913067ce4a56.

| Outfit | Uniform 4x static | Adaptive static / failed attempt | Working triangles: uniform4x → adaptive |
|---|---:|---|---:|
| No.2 Type B Leggings | 25.53 s | FAILED after 308.95 s | 31,298 → 75,588 |
| Ao Dai | 248.01 s | 186.22 s static | 275,436 → 148,200 |
| Hesychast’s Cyclas | 140.51 s | 233.02 s static | 151,520 → 236,998 |
| Lunar Envoy’s Trousers of Fending | 93.85 s | FAILED after 269.96 s | 126,430 → 323,278 |
| Étoile Longcoat | 160.93 s | FAILED after 247.55 s | 168,916 → 214,556 |
| Scorpion Harness | 76.43 s | FAILED after 61.94 s | 86,084 → 113,906 |
| Augmented Credendum Cuirass of Maiming | 201.54 s | 147.07 s static | 306,202 → 231,120 |
| Cotton Smalls / shared Valerian model | 39.92 s | FAILED after 71.98 s | 35,010 → 75,510 |
| Mistwake Kecks of Aiming | 24.16 s | FAILED after 52.40 s | 47,930 → 132,804 |
| Holy Rainbow Coatee | 172.93 s | FAILED after 870.51 s | 91,048 → 136,788 |

Across the SAME three completed-static outfits (Ao Dai, Hesychast and Credendum), mean static time is 188.77 s adaptive versus 196.69 s uniform4x and 104.34 s uniform2x. This selected subset cannot establish a ten-outfit speed improvement. All-attempt means, including elapsed failures and separate movement attempts, are 247.62 s adaptive, 151.09 s uniform4x and 90.49 s uniform2x. Those are not usable-fit generation times.

Failure stages: 2B transfer clearance/orientation; Holy Rainbow reconstruction clearance/orientation; Scorpion fixed-attachment/clearance conflict; Cotton contact-contour transition folding; Lunar missing locked vertex during reduction; Etoile and Mistwake zero-length normal/derivative during reduction. Earlier progress updates grouped reduction errors before reading their final traces; these exact error records supersede that provisional grouping.

The 2B solve used 12 orientation retries at at most three faces. Holy Rainbow used 12 retries at at most 211 faces, spending 870.51 s before failure. Each quadratic subproblem starts cold. These are concrete robustness/performance cases for the existing solver, not grounds to reject additional resolution where it is geometrically useful. No optimization or guard-policy changes were made during the timed study.

A read-only Lunar reduction replay under `outputs/adaptive-lock-audit-v1` confirms one missing protected attribute vertex. The nearest retained position is 0.0043233 mm away; it is not an exact duplicate position/payload. This is a strict identity/provenance rejection, not evidence of a conspicuous visual defect. The original timed failure remains unchanged.

Four focused tests pass: adaptive flat/curved/attachment allocation, rotation invariance, already-coarse packaging without upsampling (exact corner payload plus replayable native barycentric lineage), and fitting-proxy boundaries/bindings. Accepted meshes and resource bundles remain unchanged.

Review output: `outputs/adaptive-density-ten-v1/index.html`, `performance-comparison.json`, `quality-summary.json`, `overview-1.png`, `overview-2.png`, and per-outfit mapped final/high-fit, reconstruction and wireframe views. Incomplete stages are explicitly labelled; high-resolution fits are shown when final reduction failed. A raw pre-separation reconstruction may be shown when separation failed. No failed result is substituted with an older fit.

The adaptive sampling remains experimental. The flat-panel saving works on Ao Dai and Credendum in this run; existing downstream solvers/guards need investigation before this can replace the uniform runtime path.

## Why the adaptive attempts stopped

Read-only replays and controlled reduction probes now cover all seven stops.
The evidence manifest is `adaptive-failure-diagnosis.json`; raw captures and
reports are under `outputs/adaptive-failure-*`. Original benchmark records,
computational source hashes and accepted meshes are unchanged. No production
fix, density limit, guard relaxation or outfit-specific rule was introduced.

**2B and Holy Rainbow: nonlinear area constraints are only linearized.** The
quadratic subproblems converge to their requested linear constraints, but the
new correction can be large enough to invalidate the area approximation. On
2B face 17376, a constrained pass predicts +0.10 of the initial signed area;
the actual triangle is -0.0424. The linear constraint slack is approximately
-5e-15 mm, so loosening/tightening the ordinary residual tolerance is not the
explanation. Holy Rainbow reproduces the same mechanism: face 41342 predicts
+0.10 but has actual ratio -0.4457. Damping the previous correction chooses
the next linearization point; it does not bound the subsequent solved step.
Repeated cold starts waste additional time, but warm starts alone will not
make this nonlinear geometry constraint reliable. Actual-area-aware step
acceptance/trust regions and meaningful progress checks are needed.

**Etoile, Mistwake and Lunar: local fan retention during reduction.** Etoile
has two and Mistwake four vertices incident to two triangles with the same
three geometric vertex IDs in opposite winding after reduction. Their face
areas are nonzero, but angle-weighted vertex normals cancel. Replacing acos
with stable atan2 arithmetic leaves the same zero normals. Lunar additionally
has five such latent cancellations behind its first missing-lock failure.
A diagnostic replay pins each diagnosed vertex's immediate source-mesh
neighbourhood. Ring sets of 36 (Lunar), 10 (Etoile) and 19 (Mistwake) vertex IDs
eliminate these normal and lock failures with identical simplification targets,
error settings and fitted input positions. These are isolated causal probes,
not fully audited replacement fits. Some requested ring pins may already be
protected by the ordinary policy.

The missing Lunar point also exposes a contract mismatch. The backend locks a
position; our wrapper additionally requires that it remain represented in the
output triangles. `tools/density-reduction/diagnose_lock_contract.mjs` reproduces
the distinction with seven synthetic vertices and the exact same flags: the
small triangle disappears, its locked point becomes unused, and the position
buffer remains unchanged. The upstream implementation applies position locks
and separately removes collapsed triangles:
[vertex locks](https://github.com/zeux/meshoptimizer/blob/v1.3/src/simplifier.cpp#L474-L487),
[triangle remapping](https://github.com/zeux/meshoptimizer/blob/v1.3/src/simplifier.cpp#L1680-L1708).
The exact Lunar edge-collapse sequence has not been instrumented; the observed
unused-point condition and the missing incident-patch protection are confirmed.
Our reduction aborts before the later local-refinement quality loop can react.
Recovery needs to operate before normal construction/retention checks abort,
protecting feature fans as well as individual point positions.

**Scorpion: prescribed contours and clearance targets conflict.** The contour
step newly fixes vertices supporting eight clearance witnesses. All eight rows
then have zero free authority, while asking for 0.0051–0.0120 mm more clearance.
Their measured gaps remain positive (roughly 0.0217–0.0437 mm). This particular
rejection is not proof of visible penetration: it is an impossible combination
of hard targets. Extra iterations cannot resolve it. Contact targets and the
clearance budget must be derived together, including legitimate shape changes.

**Cotton: the contour extension introduces real crossings.** Native cloth faces
149 and 220 are valid immediately before contour conformation. Two vertices of
each are on the prescribed outline; boundary movement is about 1.4–2.2 mm.
The transition reverses their projected orientation and produces two new
cloth/skin interior intersections, absent before the step. The crossings remain
at all four tested 20/30/40/60 mm transition widths. Therefore this is not just
a face-normal comparison flag, and increasing the smoothing extent does not
address the boundary-target interaction. The transition needs orientation and
clearance awareness. This replay is entirely in the resting/static fit; no
pose, movement or rejected crotch-bridge procedure is involved.

Adaptive sampling changes local connectivity and the constraints being sampled.
These replays identify shared downstream weaknesses exposed by that change.
They do not establish that adding resolution in curved areas is undesirable.
The first bounded general repair to integrate is reduction's local protection
and retry ordering, followed by actual-area step control and consistent joint
contact/clearance handling. Each still needs full pipeline and quality checks
before any result is promoted.

## Shared adaptive pipeline repairs under validation

The production repairs address the seven static failures as shared mechanisms:

- Clearance now accepts steps against actual signed triangle areas, retaining
  progress and warm-starting the quadratic subproblems. The original gap budget,
  fixed controls and inner convergence tolerance remain in force.
- Reduction catches lost protected vertices and undefined/cancelled triangle
  fans before normals are constructed. It protects the local source neighbourhood
  and retries the same backend/target. Retained positions, UVs and complete bone
  weight lanes are unchanged.
- Contact conformation uses the complete reconstructed/refitted primary garment
  edge rather than redrawing it from sparse native knots. Source-aligned copies
  and skin follow that edge, including shared master junctions.
- Contact and clearance are solved together. Only skin-exclusive vertices inside
  the existing analyzed edge-transition band may yield. Clothing controls and
  body attachments outside that band remain fixed; clearance is not rebudgeted.

No sampler changes, global density ceiling or garment-name exceptions were added.
The accepted fitting body and resource atlas are unchanged. These changes do not
reopen the deferred 2B shape repair or the rejected crotch movement experiment.

Fresh verification is `outputs/adaptive-density-ten-v3`. Its code snapshot is
frozen throughout timing. Both earlier attempted studies remain intact; v2 was
explicitly stopped to fix an empty-transition indexing case before the final run.
Original uniform/adaptive timing records are never overwritten. Detailed results
and invariant checks follow below when the ten-case verification completes.

### Repair verification results

All ten fresh adaptive attempts in `outputs/adaptive-density-ten-v3` completed
static export (previously three). The shared solver fixes did not change the
adaptive sample positions, triangles or native barycentric lineage. The accepted
AF reference SHA-256 is unchanged. The final invariant audit passes all ten:
complete primary clothing edges remain fixed during contact fitting and later
stages; trusted UV attachments outside the declared skin-edge adjustment remain
within 1e-7 mm; retained positions, UVs and full weight lanes are exact; normals
are finite; no collapsed triangles or new reduction-orientation flags are present;
and final high-resolution clearance deficits remain within the existing tolerance.
These finite witnesses do not certify global collision freedom or animation.

The audit exposed another general stopping-rule weakness: the benchmark and
standalone reduction driver stopped after three passes even with pending error
refinement. 2B ended at 1.1784 mm sampled error and Holy Rainbow at 1.0109 mm.
A fourth pass on each unchanged fitted input reaches 0.9903 and 0.9823 mm.
Both drivers now allow up to ten local refinement passes and explicitly reject
an exhausted/failed quality result. No tolerance was increased. Their corrected
reductions and reports are in `outputs/adaptive-reduction-quality-v1`; the final
static resource manifest, independent audit and mapped gallery are in
`outputs/adaptive-density-repaired-final-v1`. Original timed exports are retained.
Movement targets were regenerated for the two changed reduced topologies and
their conversions were rerun separately. Both returned weighted candidates
(2B 29.56 s; Holy Rainbow 140.36 s, saved-stage correctness checks). The new
outputs and input hashes are in `outputs/adaptive-repaired-movement-v1`.

The original v3 measured static endpoints average 192.485 s, median 135.672 s,
range 64.770–509.474 s. These measurements PRECEDE the extra reduction pass on
two cases and are not final cold-endpoint timings for those two corrected
resources. The saved-stage verification reran their complete reduction loops in
17.75 s (2B) and 54.13 s (Holy Rainbow), with rendering running separately; these
are correctness checks, not fresh full-process benchmarks and must not be added
naively to v3 totals. The two earlier uniform measurements remain 58.464 s mean
2x and 118.381 s mean 4x. They used the earlier shared solver build; this is not
a controlled density-only speed comparison. Reconstruction and repeated
reduction are still major runtime costs (Lunar ~356 s static, Holy Rainbow ~509 s
before the fourth reduction pass). No runtime replacement is promoted.

V3 movement conversion returned four candidates; the same six pre-existing
weight/mass/slot validation failures remain separate. No native game-model
writer or physics acceptance is claimed. The deferred 2B shape issue and rejected
crotch-bridge experiment were not reopened. 86 focused and adjacent regression
tests pass on the final source, including rejection of exhausted reduction
quality. Accepted meshes, resources and original benchmarks remain intact.

## Why adaptive reconstruction is slower

Diagnosis is recorded in `adaptive-reconstruction-performance.json` with the
all-ten inventory, six same-build scoped replays and a separate exact-output
height-solver prototype. Production solver functions and accepted resources are
unchanged. Raw profiles are in `outputs/adaptive-reconstruction-profile-v1`;
the A/B probe is in `outputs/adaptive-height-trial-cost-v1`.

The original full-ten reconstruction means are 35.859 s uniform4x and 84.712 s
adaptive. Adaptive has 27.95% more triangles in aggregate but 49.51% more source
clearance witnesses. Holy Rainbow, Lunar and Etoile account for 86.90% of the
net extra reconstruction time. These figures use the original recorded runs;
the uniform run predates the shared vector-solver repair. To isolate costs,
both sampling versions of those three cases were replayed on the current same
code build, single BLAS/OpenMP threads, fresh reconstruction output folders and
unchanged prepared meshes/analysis. No fitting, movement, rendering or other
heavy job ran alongside the paired reconstruction replays. Scoped timer overhead
and local execution conditions mean these are diagnostic stage timings, not new
whole-process averages or replacements for the ten-outfit measurements.

| Same-build replay | Height solve, uniform/adaptive | Scalar clearance, uniform/adaptive | Vector clearance, uniform/adaptive |
| --- | ---: | ---: | ---: |
| Lunar | 6.27 / 110.12 s | 10.49 / 54.06 s | not used |
| Etoile | 8.20 / 12.79 s | 20.36 / 75.33 s | not used |
| Holy Rainbow | 5.10 / 29.11 s | 29.74 / 58.53 s | 43.67 / 286.07 s |

Lunar has 323,278 rather than 126,430 triangles, 17 rather than eight height
Newton steps, and 1,576 rather than 754 scalar-clearance iterations. Its height
solve spends only 12.38 s in direct sparse solves out of 110.12 s total. The
height integration's global line search repeatedly recomputes full-mesh trial
energies AND gradients, although it discards trial gradients. A single adaptive
triangle ends near the 0.05 area-ratio guard (native face 92), whereas none do
on uniform4x. Late accepted step fractions fall to 1.16e-10. These measurements
identify costly global backtracking near an orientation boundary; they do not
justify removing the triangle or weakening its orientation protection.

The isolated diagnostic A/B rebuilds exactly the same height problem, including
skin bending and fixed vertices. Both variants take 17 accepted steps and 353
objective evaluations (336 value-only requests, including one final objective
request). Avoiding the unused gradients changes neither objective values nor
accepted steps or positions: the new positions are bit-for-bit identical to the
probe baseline, which also exactly matches the saved pre-layer candidate.
Height wall time falls from 109.393 to 74.006 s (32.35% reduction), and time in
value-only requests falls from 65.169 to 26.360 s. These are height-only replay
results, not a measured new full-ten mean. The modified function is compiled
only in a diagnostic namespace; the production height solver is untouched.

Etoile's extra cost is mainly clearance: 98,176 rather than 59,736 witnesses,
and 3,754 rather than 1,301 scalar iterations. The scoped triangular back-solves
alone cost 60.30 s adaptive versus 16.18 s uniform. Witness construction takes
12.88 versus 6.84 s, so repeatedly solving the constraints costs much more than
just discovering them.

Holy Rainbow pays for a complete scalar attempt (3,061 iterations, 105 folded
triangles) and then the vector fallback. On the same current build, uniform4x
uses 2,911 vector iterations over three passes; adaptive uses 15,635 over six.
Only about 50% more triangles lead to much more solver work. The adaptive
height stage also has one face near its area guard (native face 1350). The
extra iterations and fallback work are confirmed; attributing all convergence
changes specifically to triangle aspect ratios would need another controlled
experiment. Adaptive baseline quality distributions are recorded for follow-up.

The first demonstrated optimization is value-only trial evaluation, which keeps
all geometry/detail/constraint inputs and output unchanged. Next targets are
height line-search progress near active orientation limits and the cost of
clearance convergence, including work discarded before fallback. Additional
sampling in curved/contact regions is not itself treated as a failure and no
density cap, garment-name exception or relaxed protection was introduced.

## Final quality of uniform 2x, uniform 4x and repaired adaptive

`density-quality-comparison.json` records a new matched-camera/light review of
all ten final reduced meshes from each method. The gallery is
`outputs/density-quality-three-v1/index.html`. It uses the corrected final
adaptive reductions, with original normal maps at unchanged strengths. Selected
Lunar, Cotton and Holy Rainbow views also show fresh smooth geometry normals
without texture normals. No mesh, fit, solver or movement resource was changed.

Broad shapes and mapped appearance are generally very close. Uniform2x versus
uniform4x sampled, area-weighted 95th-percentile surface separation is
0.421–0.653 mm for nine outfits. Credendum is the exception at 1.104 mm, with an
isolated sampled maximum of 14.081 mm; that is disagreement between fits, not
proof that either is wrong or that the difference is visible. Adaptive versus
uniform4x p95 separation is 0.431–0.790 mm across the ten. These finite nearest
surface samples stay within native material/part domains but may match nearby
sheets; they are neither exhaustive maxima nor authored-target accuracy scores.

The current practical assessment is uniform2x as the strongest quality/time
baseline, with uniform4x retained as a conservative higher-resolution reference
for complex/local differences. Higher working density does not produce a
consistent large visible improvement after reduction in this set. Adaptive
broadly matches uniform4x but has no demonstrated consistent visual advantage;
Cotton's adaptive exposed skin shows more fine surface roughness, visible with
and without texture normals. Uniform variants also retain some local artifacts.
This review does not claim that every outfit is ready as a finished custom fit.

All thirty meshes have zero collapsed triangles/new reduction orientation flags
and at most 1 mm sampled reduction error against their OWN high-resolution fit.
That checks reduction fidelity, not whether the preceding fit is correct. Final
triangle totals are 468,272 uniform2x, 468,512 uniform4x and 510,456 adaptive
(8.95% above uniform4x). Adaptive retains more triangles particularly on Lunar
(65,582 versus 40,818), Cotton (14,706 versus 11,830) and Mistwake (29,936 versus
15,636). Extra triangles alone do not establish better fitting quality.

The uniform runs and repaired adaptive use different shared solver revisions.
This is an assessment of available final results, not a controlled density-only
quality experiment. All thirty input mesh hashes were checked unchanged. No
new global collision audit, animation or physics comparison was performed.

## Uniform 1x runtime-density trial

The user selected the intended split of 1x for runtime working density, subject
to acceptable timing/quality, and 2x/4x for custom fitting. The completed trial
is `one-density-runtime-trial.json`, with raw results under
`outputs/uniform-one-density-ten-v2` and matched original/1x/2x/4x/adaptive
renders under `outputs/density-quality-one-through-four-v2/index.html`.

All ten fresh static runs pass. Mean static processing is **34.118 s**, median
**31.687 s**, range **12.327–59.918 s**. This includes per-outfit source reads,
density calibration, analysis, reconstruction, bindings, fitting, smoothing,
support routing, density packaging and OBJ export. It excludes the separate
experimental movement-validation stage. Mean static process peak memory is
297,653,862 bytes, maximum 585,547,776 bytes. Stage means include reconstruction
9.920 s, preparation 4.680 s, binding 4.627 s and fitting 3.830 s. No saved
garment preparation or reconstructed fit was reused. Body atlas and source
construction evidence are shared input resources as before. No heavy review,
tests or audits overlapped the timed batch.

The original ten-case attempt, `outputs/uniform-one-density-ten-v1`, is retained:
nine static successes and one Holy Rainbow cleanup failure. The refit accepted a
0.0001072288 mm source-gap deficit, then cleanup froze its support vertices and
rejected deficits above 0.0001 mm. Actual clearance remained positive at
3.0556973 mm versus the 3.0558045 mm target. A general two-free-planar-sheets
fixture reproduces the mismatch: normalized residual convergence can still
leave 0.0001218 mm physical error when row authority exceeds one, causing a
later fully fixed handoff to fail. This was not evidence that 1x lacked enough
geometry to represent Holy Rainbow.

The general fix scales the quadratic tolerance by maximum row authority so its
physical residual meets the declared gap tolerance. The vector fallback gets
half that tolerance because its return criterion allows twice the supplied
tolerance. Final transfer validation is tightened from 2*tolerance to tolerance;
fixed-control rejection and original gap budgets are unchanged. The new frozen
handoff regression and all **88** focused/adjacent tests pass. No thresholds were
loosened, and no garment-name exceptions were added. A fresh full-ten run on a
single frozen build then completed ten static fits, including Holy Rainbow first.

Independent checks pass on all ten: exact retained positions/corner UV/full
source weights and native lineage; source payload unchanged; normals match
freshly recomputed normals; primary garment edges remain exact; unadjusted UV
attachments and declared clearance pass; no collapsed triangles/new reduction
orientation flags. The accepted AF fitting reference hash is unchanged.

This 1x uses the SAME simplified fitting-density reference as the earlier 2x/4x
tests (17,700 fitting-reference triangles versus 24,290 in the full AF reference).
The nominal final full-AF density remains a cap: these already-coarser meshes
are retained rather than subdivided. Backend target arguments are bounded by
input triangle count, and a regression verifies exact payload retention in this
case. Final measured full-AF density factors span 0.681–0.780, with 329,672 total
triangles across the ten outfits. The label is relative to the fitting reference,
not a promise of matching the full native AF triangle count.

Matched mapped renders retain the broad shapes closely enough to support 1x
as the runtime WORKING-DENSITY candidate, with 2x/4x available for custom/local
work. Sampled p95 separation from 2x is 0.480–0.997 mm on nine outfits; Credendum
is 1.294 mm, with isolated larger differences. This measures disagreement,
not authored AF fit accuracy. The higher-density studies use earlier shared
solver builds, so neither timing nor shape differences isolate density alone.

Movement validation still returns four candidates and the same six existing
mass/weight/slot failures. For the FOUR successful cases only, whole-attempt
mean is 51.679 s and maximum 127.770 s, including the trial's extra pose/weight
validation. These are not a full-ten usable-fit average or game-runtime timing.
No native writer, live PHYB acceptance or production runtime integration is
claimed. The working-density split is supported; those integration issues remain.
