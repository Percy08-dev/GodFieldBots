# Standard Model4 optimized update adoption

Date:2026-11-17. User-authorized adoption of normal MLP microbatch and sequence
shared-prefix execution, under [ADR0046](../adr/0046-standard-bounded-ppo-updates.md)
and [the accepted design](../design/ppo-update-adoption.md).

## Scope and current state

Design gate READY at `d2391d3`; implementation and final independent evidence
reviews are FINAL READY. Root accepts implemented source
`dece918e823172d75ab9e26f532b9e01810a65d7` after the checks below.
Baseline source `b3831a0`; user-provided feature checkout and preexisting five
untracked analysis/session/fixture-lock files are preserved. No Simulator or
dependency changes are intended.

The user explicitly accepts extreme-setting OOM/capacity risk. Normal defaults
are the target, not a guarantee that every formerly admitted full1024-gradient/
wide-network combination fits. Retained activation memory is still counted;
conservative caps and explicit preallocation/terminal failure remain. No new
activation-rematerialization/VJP mechanism, input dropping or old-loop fallback.

The earlier architecture counterexample remains valid: reference estimated
729,404,960B versus876,964,176B for fixed storage plus fourfold retained FF alone
in a full1024-gradient/wide-FF case. The finding's disposition is the user's
explicit requirement change, not a claim that staging removes those gradients.
Practical long-prefix/default32-gradient inputs and avoidable padded storage
expansion remain covered by bounded frame staging.

All Model4 paths must derive the normal route without a private experiment
capability, including legacy/public numeric, owned, fresh/resume/campaign and
native-Source numerical workers. Frozen older learners remain unchanged.
Ordinary source-matched resume stays strict; old paused parents require their
recorded revision, never a rewritten producer digest.

## Baseline check

PASS41/SKIP1,13.42s before implementation:

```sh
UV_CACHE_DIR=/tmp/gfb-update-uv-cache uv run --no-sync pytest -q tests/test_hpo_numeric.py tests/test_learning_update_execution.py
```

## Code verification

PASS focused mechanism/reference/capacity selection141checks/1skip(26.93s),
normal Wire6/Wire7/owned/route/telemetry124checks/1skip(89.41s), Source/native/
campaign174passes with an older-preload fixture1failure/4errors subsequently
corrected and affected older-worker28checks rerunPASS(12.42s). Explicit Wire6
route/restore1PASS(4.61s), private-reference CPU/telemetry4PASS(8.32s), final
focused57PASS(12.69s). These selections overlap; they are not a unique-total count.

Main focused command:

```sh
UV_CACHE_DIR=/tmp/gfb-update-uv-cache uv run --no-sync pytest -q tests/test_ppo_update_adoption.py tests/test_hpo_numeric.py tests/test_learning_update_execution.py tests/test_learning_update_admission.py tests/test_learning_update_boundaries.py tests/test_learning_update_diagnostics.py tests/test_learning_update_benchmarks.py tests/test_hpo_progress.py tests/test_ppo_update_launch.py
```

141PASS/1SKIP. The real-worker host selection was:

```sh
UV_CACHE_DIR=/tmp/gfb-update-uv-cache uv run --no-sync pytest -q tests/test_hpo_wire.py tests/test_hpo_owned_wire.py tests/test_hpo_owned_run.py tests/test_hpo_progress.py tests/test_ppo_update_launch.py tests/test_learning_update_telemetry.py
```

124PASS/1SKIP. Source/lineage/campaign/native and older-worker selection:

```sh
UV_CACHE_DIR=/tmp/gfb-update-uv-cache GFB_HPO_NATIVE_CANDIDATE=/tmp/gfb-ppo-adoption-native-9yjjiue6/gf_native.so uv run --no-sync pytest -q tests/test_hpo_source.py tests/test_hpo_lineage.py tests/test_hpo_campaign.py tests/test_hpo_native.py tests/test_structured_numeric_worker.py
UV_CACHE_DIR=/tmp/gfb-update-uv-cache uv run --no-sync pytest -q tests/test_structured_numeric_worker.py
```

The first command yielded174PASS/1FAIL/4ERROR from the older test bootstrap's
stale broker argv; the narrow test-only correction yielded28PASS in the second.
The native candidate was a byte-identical installed extension copy, not a rebuild.

Independent review fixes: phase-local event arrays now trim as views before
gather/one-hot expansion, and suffix temporaries refine with prefixes while all
gradient windows remain held. A shared optional diagnostic factory disables
ordinary setup failures without catching control exceptions or authoritative
learning/Source/save operations. Its focused RED8→GREEN8 and affected real-worker
75checks PASS(43.10s); scoped Ruff/mypy12files plus final3affected files and
whitespace checks pass. The parent environment remains minimal.

The final guard regression selection was:

```sh
UV_CACHE_DIR=/tmp/gfb-update-uv-cache uv run --no-sync pytest -q tests/test_hpo_progress.py tests/test_ppo_update_launch.py tests/test_hpo_wire.py tests/test_hpo_owned_wire.py
```

PASS HOST normal CUDA checks:

```sh
GF_RUN_CUDA=1 UV_CACHE_DIR=/tmp/gfb-update-uv-cache uv run --no-sync pytest -q tests/test_hpo_cuda.py
```

10PASS(8.69s), covering normal Model4 update/resume/RNG and shared-network/
participant behavior. Two additional synthetic GPU cases (GRU/Transformer)
exercise valid1024history/default32 gradients and a128event burst in the suffix,
implicit normal dispatch versus explicit private reference, existing gradient
tolerances/gradNone/optimizer-step checks. Both PASS; record
[streamed-cuda-check.json](../../runs/ppo-update-adoption-v1/streamed-cuda-check.json).
No performance or learning-quality conclusion comes from these component checks.
Optional-free current-source CLI help also passes with ML/native import blockers.

## Normal live execution and original audits

PASS nine no-private-spec invocations, six distinct parents,192natural games.
For each MLP/GRU/Transformer: fresh continuous2updates, separate fresh pause after
update1, then immediate resume to update2. All continuous/resumed final parents
are honestly `incomplete/update_cap`; the intermediate states are `paused`.
These are bounded acceptance smokes, not completed formal training.

The root-prepared [normal validation plan](../../runs/ppo-update-adoption-v1/normal-validation-plan.json)
contains nine invocations/six parents across three models, with every pause
immediately followed by resume under its original deadlines. It retains the
192width/twolayer/seed17/workers4/concurrent2/games16×updates2/epoch1/D1M/wall600
and original caps. No experiment execution ref is passed. Final audits validate
each final parent once and all nine distinct invocation receipts separately.

The [root controller](../../runs/ppo-update-adoption-v1/run-normal-validation.py)
called the original coordinator/train entry exactly once per invocation, through
the original GPU reservation, collector, numerical worker, Source, save and cleanup.
It observed actual bounded stderr route facts: MLP `microbatch`, sequences
`shared-prefix`, with updates[1,2] for continuous,[1] for pause,[2] for resume.
Each invocation passed both absent-private-spec and actual-route assertions;
[execution results](../../runs/ppo-update-adoption-v1/normal-execution.json).

```sh
UV_CACHE_DIR=/tmp/gfb-update-uv-cache uv run --no-sync python runs/ppo-update-adoption-v1/run-normal-validation.py --freeze runs/ppo-update-adoption-v1/source-freeze.json
```

PASS all9subprocess exits0. No tests/audits/reviews overlapped these runs. The
[278-file freeze](../../runs/ppo-update-adoption-v1/source-freeze.json), checked
before/after/finally, SHA256
`56b566c031b6bad8128c22f190d9cb45dde2cc0d30881302791a7f139b548a56`, pins
source, helpers, configs/controller/plan, native binary and Simulator specs.
Controllers require that exact measured revision and fresh output namespaces;
the recorded commands identify completed invocations, not overwrite operations.
Simulator revision `91d5926a7572db327eaea3751e7c24f428120996`; native extension
SHA256 `0d5d0b242b1a08aafa22039f6c7c5921f2555cfcbf7c801c899e14573054aeda`.
Model4/collection7/proof4/registry5/pool1 and numeric6/Wire7 contracts retain
their original meaning. No Simulator, native or dependency change.

[Strict audit](../../runs/ppo-update-adoption-v1/strict-audits.json) PASS:
`validate_hpo_parent(require_complete=False,max_owned_bytes=2GiB,deadline=180s)`
on all6final original parents, with Source and complete numeric checks. Original
file identity before/after is unchanged:90files per continuous parent and123per
paused/resumed parent,639file instances total. All9original GPU termination
receipts are checked with their distinct invocation/campaign IDs and run IDs;
all5resources per invocation are reaped. Each resumed parent retains exactly
its original created/admission/execution/wall deadlines; wall budget remains600s.
No fake Source, rewritten producer or receipt, dropped episode or action/weight
equality gate across independent trajectories was used.

## Small fixed-input screen

PASS the18-update common-path diagnostic screen. It uses only batch0/G0 for each
model with three paired repeats; six warmups are separate.
Every run restores weights, Adam presence/state, CPU/CUDA RNG, PCG and step0.
Normal `_training_execution=None` is compared with private explicit baseline,
observing actual resolved branches. Historical input producer import remains
explicitly diagnostic; it does not relax ordinary resume source matching.

```sh
UV_CACHE_DIR=/tmp/gfb-update-uv-cache uv run --no-sync python runs/ppo-update-adoption-v1/run-fixed-screen.py
```

Exit0,111.68s; no tests/audits/reviews overlapped measurement. The
[controller](../../runs/ppo-update-adoption-v1/run-fixed-screen.py),
[request](../../runs/ppo-update-adoption-v1/fixed-screen/request.json) and
[result](../../runs/ppo-update-adoption-v1/fixed-screen/result.json) pin source,
runtime, historical inputs and excluded work. Forward/reverse/forward ordering,
same restored state and common adapter; actual normal branches verified on all9
measured normal updates and the three separate normal warmups.

| Model | Normal route | Median paired update wall-time reduction |
| --- | --- | ---: |
| MLP | microbatch | 86.57% |
| GRU | shared-prefix | 90.19% |
| Transformer | shared-prefix | 89.90% |

This screen finds no common-path regression on those inputs. Three pairs per
model, one batch and shared allocator caches limit the inference. These are
update-core diagnostic timings, excluding collection, full Source validation,
FD ownership, snapshot/save and retirement; they do not predict total runtime.

Earlier [optimization measurements](learning-update-optimization.md) remain
historical source-pinned evidence; they are not relabeled as measurements of this
new default or a quality/HPO/final-test pass.

Both final correctness/specification/quality and architecture/conformance reviews
are FINAL READY with no blocking findings. Read-only reviewers independently
checked all278frozen hashes, actual route/spec observations, deadline preservation,
receipt/audit counts and reproduced the paired screen summaries. They did not
rerun training, tests, CUDA checks or full Source audits. Root's final file-hash,
artifact-count, local-link and whitespace checks pass; no production source
changes followed the measured implementation commit.

NOT RUN: whole suite, repeated old84-update/18-run experiment, formal HPO,
learning-quality evaluation or final test. Extreme-setting capacity is not
guaranteed. This acceptance covers the authorized normal-path adoption.

## Native HPO6 MLP input preparation on the 256-game workload

The CUDA tests start from `88a86f6` and use the Sacrifice Simulator at
`6d50603dab3f6d2df34ea4e433bab7dca96f52c1`, seed 17, and the standard
4-epoch, minibatch-64 configuration. Each fresh comparison uses 2,621
learner decisions from 5,081 accepted decisions and takes 164 Adam steps.
The native MLP planner admits the complete candidate-padding groups in
sorted order. Capacity rejection uses the original ordered prefix and
staging planner. The network takes direct views of complete packed MLP
frame tensors while their existing owners retain them through backward.

| Configuration | PPO update median, seconds | Collection start to save end median, seconds |
| --- | ---: | ---: |
| Baseline | 17.69 | 30.66 |
| Complete-group planning | 15.99 | 29.30 |
| Planning and full-window operand views | 15.61 | 28.59 |
| CUDA Graph for heads, loss and backward | 17.80 | 30.75 |
| Planning and CUDA Graph | 15.82 | 28.73 |
| Planning and combined finite checks | 16.03 | 29.42 |

Each row has two real runs. Native packing produced 927 groups, with 2,781
blocking H2D copies totaling about 386 MiB and 0.30 seconds. Of 925 exact
frame-and-candidate geometries, only two calls repeat a geometry. The Graph
prototype uses the three most frequent exact head shapes and replays 166 of
927 groups. After fixing critic gradient capture and ensuring independent
gradient storage, its recorded loss metrics, saved optimizer tensors and
weights match.
Warmup and capture took 0.21–0.27 seconds. The process Torch allocated peak
at update completion was about 384 MiB with Graph and 246 MiB with the
baseline and adopted input paths. The Graph and combined-check experiments
remain in the isolated benchmark. The adopted paths have no retained graph
pool or extra input bank.

Separate diagnostics compare all 10,484 endpoint losses and all 164
gradients before and after clipping, with byte-identical results. The host
timers in those paired diagnostic runs report 2.03 to 0.24 seconds for
planning and 7.42 to 6.70 seconds for grouped input, forward and loss.
The real matrix and gradient comparison are retained in
`runs/rust-sequence-hpo/ppo-update-optimization/{matrix,gradient-parity}.json`.

Two updates in one process measure 17.92 to 15.13 seconds for the first
update and 17.38 to 14.67 seconds for the second. In the paired run the
collection-start-to-save-end intervals are 31.11 to 28.36 seconds and
31.23 to 28.18 seconds. Both generations match the reference PPO input
arrays apart from opaque history cursors. The recorded loss and diagnostic
metrics, weights, Adam tensors, and optimizer and shuffle metadata match.
The relevant Python checks pass 104 cases, with two optional cases skipped.
Independent architecture and correctness reviews cover the packed-plan
capacity fallback and the full-window operand lifetime.

## Additional native HPO6 MLP update optimization

The comparison starts with the usual input-optimized path described above.
The real HPO6 benchmark again uses 256 games, seed 17, and initial committed
weights and Adam state. GPU and process traces are separate diagnostics.
The timed runs use the ordinary operation through the original HDD and
inference publication.

The CUDA-only 36-group trace shows 79 ms of stream activity within a 684 ms
window. The CPU/CUDA trace shows 73 ms within an 802 ms window. Kernels have
a median duration of about 1 microsecond. The detailed trace has 1,236
one-hot operations, 28,054 CUDA allocator allocation events and 78
candidate recomputations during the 36 backward calls. The full-profile
update takes 21.53 seconds. The observed activity percentages apply to these
traced windows.

The width-16 geometric plan matches the observed 927 groups. Width alone
would require 656 groups across the 164 logical minibatches. The additional
candidate padding rule explains the remaining subdivision. Candidate and
event padding add 42.7% and 79.9% to their actual slots across four epochs.
Width 32 has 786 groups and adds 44.8% and 84.9%. MLP batches use ragged event
lengths within a group without separate event-length bins.

| Configuration | Update median, seconds | Collection start to publication end median, seconds |
| --- | ---: | ---: |
| Optimized input baseline | 15.76 | 30.50 |
| Direct Autograd for one candidate chunk | 15.24 | 28.73 |
| Direct FP32 one-hot only | 15.75 | 29.55 |
| Single candidate chunk and direct FP32 one-hot | 14.74 | 28.25 |
| Width 32 numerical variant | 13.84 | 27.72 |

Each row has two runs. The first rounded difference between the baseline and
width 32 occurs before the first Adam step. The first logical minibatch has
the same 64 endpoints and different group boundaries. Forty-two per-endpoint
losses differ by at most 7.15e-7, and pre-clip gradients differ by at most
2.53e-7. The saved weights differ by at most 0.02466 after 164 Adam steps.
Width 32 remains a numerical experiment.

The adopted implementation follows
[ADR0076](../adr/0076-packed-hpo-mlp-training-operands.md). Separate diagnostics
match the loss bits of all 10,484 evaluations and the gradient bits for all
164 updates before and after clipping. Both normal consecutive updates
match the saved weights, Adam tensors, RNG and recorded diagnostics.
In that pair, the first update takes 16.37 to 14.67 seconds and the second
takes 15.33 to 14.34 seconds. The collection-to-publication intervals go
from 29.92 to 28.05 seconds and from 29.19 to 28.23 seconds. Process Torch
peak allocated memory is about 246 MiB initially and 375 MiB by the second
update for both configurations. The complete process-tree PSS peaks in this
pair are 3.81 and 3.74 GiB.

Ruff and the diff check pass. The final targeted Python suite passes 107
cases with two skips and the existing read-only NumPy warning. Independent
architecture and correctness reviews are READY. The traces, grouping
analysis, comparisons and gradient evidence are retained in
`runs/rust-sequence-hpo/ppo-update-additional/`.

## Batched categorical expansion and the fixed HPO MLP frame prefix

The input-optimized baseline includes the single-candidate-chunk and FP32
scatter changes of ADR0076. The tested native CUDA HPO6 run uses seed 17,
256 games, 927 physical groups and 164 Adam steps in the first update. The
latest-frame selection has 2,621 unique frames per epoch. The fixed prefix
has 16 exact row widths, and width 16 accounts for 433 groups and 6,928
of 10,484 evaluated frame rows. The complete group has 925 distinct
geometries. The most frequent 256-candidate scorer chunk shapes are rows
4, 3 and 2, with 295, 272 and 166 calls.

Two independent isolated trials per row give these update times. The
isolated Graph prototype includes its capture in the update timing.

| Trial | PPO update median, seconds |
| --- | ---: |
| Current baseline | 14.59 |
| Batched categorical scatter | 14.13 |
| Split adjoints and no-grad diagnostics | 14.53 |
| Graph of the fixed state, card and hand prefix | 13.35 |
| Batched scatter and prefix Graph | 13.11 |
| Batched scatter, prefix Graph and Autograd changes | 12.90 |

The standalone weight-view split and no-grad diagnostics are within trial
variation. The normal path uses only batched categorical scatter and the
prefix Graph under [ADR0077](../adr/0077-packed-hpo-fixed-frame-graph.md).
Whole expanded feature banks remain unnecessary. The estimated immutable
FP32 one-hot bank would occupy about 94 MiB for frames and 18 MiB for
candidates before group buffers or any additional transfers.

In two consecutive ordinary updates using the final product source,
first-update time goes from 14.67 to 13.21 seconds and second-update time
from 14.06 to 13.15 seconds. Collection start to publication end goes from
28.05 to 26.24 seconds and from 27.69 to 27.11 seconds. Process-tree PSS
peaks at 3.77 and 3.79 GiB. Torch allocated peak goes from about 246 to
256 MiB in the initial update. Both runs peak around 375 MiB by the second
update. The private pool is 24 MiB plus 214,304 bytes of static buffers,
and the explicit-pool probe measures about 0.03 seconds for capture and
0.13 seconds for retirement.

The 36-group CPU/CUDA trace records 18 captured groups and 36 Graph launches
in the final path. The corresponding width-16 prefix forward and linked
backward represents about 17% of baseline launch calls. Total launch API
calls are 43,428 to 34,488 and device kernels are 43,428 to 40,932. CPU
Autograd engine ranges are 323 to 302 ms. The observed Graph-boundary
copy operations occupy 0.23 ms of device execution in that window.
The profiler perturbs wall time; ordinary comparisons above have no probe.

PPO input operands, all 10,484 per-endpoint losses, and every one of 164
clip-before and clip-after gradients match. The full diagnostic update
replays the Graph 433 times and confirms its retirement. Both ordinary
updates match weights, Adam tensors, RNG/shuffle and training diagnostics.
Raw provenance frames only differ at their opaque history cursors.

The scoped CPU suite passes 184 cases with two skips, including MLP, GRU
and Transformer and the graph capacity/failure-owner checks. Ruff and the
diff check pass. Independent architecture and correctness reviews are
READY. The trace windows, exact shape frequencies, timings, and numerical
checks are retained in `runs/rust-sequence-hpo/ppo-partial-frame/`.
