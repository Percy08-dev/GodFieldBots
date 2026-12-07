# GodFieldBots architecture

## Status and scope

[ADR0108](adr/0108-versioned-config-presets.md) defines the HPO and ordinary
training [preset release catalog](../configs/preset-releases.toml). The catalog
binds published entry paths and their configuration inputs by digest. Successors
inherit capabilities or cite an accepted decision for each removal. Existing
runtime loaders retain ownership of resolution and saved-run provenance.

[ADR0097](adr/0097-producer-owned-json-digests.md) binds the Native collector's
control receipts to the bytes committed by its SQLite writer. Live PPO Source
uses the collector's private metadata after verifying the sealed Pack and run
ownership. The numeric writer records the identity and digest of the published
rollout manifest. Source verifies the held file's contents once before the
learner updates. Python structured producers derive a frame or candidate
digest once and reuse verified event prefixes when slicing a participant's
history. Public constructors and persisted-data readers validate supplied
digests when acquiring independent inputs.
[Verification](verification/producer-owned-json-digests.md)

[ADR0094](adr/0094-neural-pt-persistence.md) adopts PT as the neural checkpoint
and PPO operand format for new runs. Numerical owners acquire typed tensors.
Control owners bind small manifests, inventory, size and original file identity. Continuous
serving uses the learner's immutable inference snapshot. Explicit hash
verification checks acquired payloads against their saved digests. Native
collection registers a shared-server cohort before admission and uses its
producer-owned compressed Pack through SQLite and staged HDD publication.
Physical Pack and semantic Source audits retain their respective entry points.
[Verification](verification/neural-pt-persistence.md)

[ADR0095](adr/0095-native-rollout-metadata.md) stores Native PPO selection values
in the existing PT tensors. The audit reconstructs each selection and derives
array names from the persisted episode, frame and event-block order. It reads
the earlier PT rollout schemas as well.

[ADR0119](adr/0119-zstd-native-ppo-rollouts.md) compresses Native PPO numerical
payloads before the temporary file receives any data. File receipts bind the
stored bytes and the basename selects decompression on numerical reads. A
temporary memory-backed archive supplies seeks to the existing Torch reader.
Control-only readers accept both rollout basenames without decoding tensors.

[ADR0120](adr/0120-zstd-native-rollout-manifests.md) compresses the Native PPO
rollout manifest before publication using the bounded HPO JSON codec. The
committed file map selects the basename and binds the stored bytes.
Numerical readers and diagnostics also accept historical plain JSON.

[ADR0090](adr/0090-single-shared-testserver.md) adds explicitly selected
single-process Simulator collection for native PPO and HPO with revision
`2e8435e`. The collection owns one seed plan and one process.
Independent actors create their exact slots within the existing concurrency
budget. Healthy process stop confirms archive settlement before Source sealing.
Episode pairing, inputs, and the evaluation workflow keep their original owners.

[ADR0088](adr/0088-simulator-v3-startup-v2-adoption.md) chooses Simulator
`2205363` for fresh V3 HPO runs. The new release uses startup v2 and HTTP
`errors`. Both V3 releases share their gameplay input contract and bind their
executables and source inventories independently. A resumed run uses its
recorded preset and executable identities.

[ADR0087](adr/0087-testserver-startup-v2.md) specifies the managed TestServer
startup-v2 profile for compatible Simulator releases. The process owner
checks the reported persistence policy. Python and Rust continue to attest
the v1 HTTP lifecycle identity. New releases use the `errors` logging profile
with Replay and Source persistence enabled. Existing presets use their
recorded Simulator pins and startup-v1 settings.

[ADR0086](adr/0086-model5-parallel-base.md) defines the single Model5 MLP
base for current-frame and causal-window runs. State, hand, full visible
event intervals and existing history aggregates enter the first position-aware
state projection. Short event intervals reuse fixed contraction coefficients.
The same bounded Source plan reconstructs windows with gradients during PPO,
and the same acknowledged, per-seat input ownership bounds inference history.
Current candidate and ordered-card terms are independent of the state projection.
The Model5 selector and native capability reject prior experimental Model5
descriptors. HPO6 fixes the architecture and window width within each study.
[Design](design/model5-parallel-base.md) · [Model catalog](models/README.md)

The CUDA Model5 service uses thread-local inference mode when every checkpoint
bound to the collection is a W8 parallel-window MLP. The scoring thread enters
the context under the existing Torch lock. The service retains acknowledged
per-seat projections through its normal sequence owner and clears the mode
selection during collection retirement. [Runtime design](design/model5-pytorch-runtime-experiments.md) ·
[Verification](verification/model5-pytorch-runtime-experiments.md)

The [TorchRL evaluation](verification/torchrl-model5-inference-evaluation.md)
uses isolated replay to compare the existing Model5 W8 CUDA service with the
official TorchRL service loop over the same Native FIFO and acceptance path.
It also exercises the stock thread and process transports.
The [evaluation design](design/torchrl-model5-inference-evaluation.md) records
the batching, per-participant history, and fixed-slot boundaries. A follow-up
uses a marker-only adapter in the isolated 256-game shared TestServer comparison
and passes the original Source audits through one PPO update per trial.

[ADR0081](adr/0081-hpo6-checkpoint-evaluation-concurrency.md) adds an opt-in
HPO6 evaluation width. The checkpoint and final evaluation projections use
the same selector and existing fresh-worker admission. The training scheduler
and its configured concurrency retain their original ownership.
With an exclusive Eval6 reader, completed episode decoding retires before
the next episode while the original identities and evidence stay bound.

[ADR0079](adr/0079-simulator-v3-direct-defense.md) describes the initial
Simulator v3 release for HPO6 convergence runs. The acting player's `defense:direct` group
distinguishes direct response from CostCut support. The v3 event bank and
Journal bind the full Action profile, including the Fogged target's raw events,
and use the existing numerical layout.

[ADR0078](adr/0078-model-documentation.md) defines the [model catalog](models/README.md).
The documentation tool reads existing CPU model factories and representative
synthetic inputs. An opt-in `model-docs` uv group provides torchview and its
Python Graphviz dependency. Rendering uses the system `dot` executable.

[ADR0074](adr/0074-rust-player-sequence-hpo.md) extends the Rust HPO6
collection and save/resume path to Model4 GRU and Transformer by explicit
CUDA recipe. The [verification record](verification/rust-player-sequence-hpo.md)
tracks each model's runtime evidence and the shared GIL and request supply
measurements.

[ADR0072](adr/0072-sacrifice-eligibility.md) makes Discard and Sacrifice use
the same item eligibility in new HPO6 convergence runs. The new Action
profile inherits the existing Simulator release and binds the corrected
Python and Rust candidate pool.

[ADR0070](adr/0070-pestle-mirage-simulator.md) binds the Dangerous Pestle and
Mirage Simulator patch inherited by ADR0072. The Simulator owns the composed
attack attribute and actual target draw. The new shared Action profile binds
the patched release and selects opponent submissions for effective Mirage
through the existing Python and Rust candidate searches.

[ADR0069](adr/0069-moon-dream-simulator.md) binds the combined Moon God,
Dream, and Strength Powder release used by an earlier HPO6 convergence run.
The Simulator owns the automatic Full Moon Blade attack. Existing
actor-visible event and candidate interfaces carry its projection.

[ADR0068](adr/0068-concealed-dream-draw.md) defines how CardInstance accepts
concealed Dream draws. Journal and Replay retain the actor's original event
positions and hashes. Python and Native omit these draws from model features
and measure the history window over the remaining events.

[ADR0067](adr/0067-dream-simulator-contract.md) pins the Simulator's Dream
exclusions and separate CostCut armor compatibility for the shared HPO6
path. Python and Rust validate the named release independently of the
Strength Powder completion rule. The [verification record](verification/dream-simulator-contract.md)
tracks new-run and historical compatibility evidence.

[ADR0065](adr/0065-staged-native-collection-storage.md) defines opt-in
collection staging for supervised native PPO and HPO6. The existing writer
collects on tmpfs, then copies the closed SQLite Pack to dedicated ext4.
[ADR0104](adr/0104-staged-copy-producer-seal.md) uses the writer's seal and
the identity of its copied files for publication. Saved-data readers and
audits independently verify the files when they use them.
[ADR0102](adr/0102-staged-collection-writeback.md) replaces explicit
synchronization of the successful copy and installation with
OS writeback. The publisher commits the existing SQLite catalog transaction
and binds Source ownership to the installed files before projection. Same-boot
resume requires the intact collection artifacts associated with committed updates.

[ADR0103](adr/0103-opt-in-native-resource-diagnostics.md) enables native
resource accounting and CUDA sample files only in the explicit host
performance diagnostics mode. Authoritative retirement and checkpoint
records use the existing lifecycle.

[ADR0064](adr/0064-hpo-storage-and-compression.md) adds TOML-selected HPO
destinations and checks live mount and write readiness before opening
storage. Managed servers keep pair-scoped HTTP capture on tmpfs. After server
shutdown, diagnostics retain failing pairs by default in a separate archive.
New HPO update controls use zstd with stored-byte hashes and bounded,
format-aware Python and Rust readers. Historical parents retain their
recorded configuration and JSON format.
[Verification](verification/hpo-storage-and-compression.md) records coverage
and the physical performance comparison conditions.

[ADR0063](adr/0063-hpo-checkpoint-evaluation.md) adds Model4 per-update
diagnostics and opt-in checkpoint evaluations on owned HPO schemas 4–6.
The HPO learner derives diagnostics from the original loss operands, rollout
values and optimizer steps. The campaign drives serial training slices and
independently admitted validation panels. Rust G0 and pause settlement retain
the current supervisor's ownership, and checkpoint linkage has its own
authority. The final-D objective and ordinary PPO semantics retain their
existing contracts. [Verification](verification/hpo-learning-diagnostics.md)
records the results and remaining runtime evidence.

[ADR0057](adr/0057-rust-ppo-training-data.md) accepts the versioned Rust PPO
training-data route for Model3 and Model4 MLPs. The acting game task retains
the accepted learner operands. The original writer binds them to sealed
Journal and Replay records before the local learner receives the arrays.
New-mode training, completion, resume and evaluation use committed Pack
SHA-256 evidence. Explicit diagnostics retain full Python reconstruction.
The native MLP learner sizes complete padding groups before allocating them
and uses ordered prefix planning when a group requires further subdivision.
Full packed MLP groups use the original GPU operand views through backward.
In the admitted native CUDA HPO MLP group, categorical inputs are generated
directly in FP32 and a single candidate chunk retains its ordinary Autograd
activations through backward. [ADR0076](adr/0076-packed-hpo-mlp-training-operands.md)
records this scope and the capacity and numerical verification.
The measured native HPO CUDA MLP also batches categorical expansion and
uses an update-scoped width-16 Graph for the fixed state, card and hand
prefix. [ADR0077](adr/0077-packed-hpo-fixed-frame-graph.md) records the
original-group admission, exact CUDA scope and private pool retirement.
The [verification record](verification/rust-ppo-training-data.md) records the
parity, saved-state and matched CUDA results behind adoption.

[ADR0054](adr/0054-single-process-rust-player-runtime.md) accepts the owner's
[single-process Rust player plan](design/rust-player-runtime-approved-plan.md)
and the independently reviewed [bounded design](design/rust-player-runtime.md).
The [ordinary Rust packing path](design/rust-player-checked-candidate-reuse.md)
reuses validated candidate pairs and cached Pack data within the exact
synchronous owner. Original verification gates the Source handoff and
numeric manifest publication.
The bounded native v5 search/RNG/Random/Heuristic/Refresh core passes independent
correctness and conformance review after two local parity repairs. Its owned
array-serving/async-dispatcher/transactional-RNG component also passes both reviews
after retirement/timer failure repairs, including actual CUDA row/RNG checks.
The common live HTTP/game actor and both real A/B schedulers also pass scoped
correctness/conformance after failed-service custody and Refresh-domain repairs,
including genuine overlap/natural/Replay/fault smokes. The same-process thread-storage component also passes engineering reviews after
failure-custody repairs, with real SQLite/J6/Pack and one recording account.
The standalone supervisor/host protocol and installed companion pass scoped
independent reviews after four phase-clock, group-identity, ACK and packaging
repairs, with actual Linux process/kernel and both namespace-direction checks.
Targeted retained-bank storage measurements pass only their recorded shaped-bank/
small-terminal scope. Pure closed normal/HPO6 configuration also passes both independent reviews;
legacy entries explicitly refuse new selectors; the separately reviewed timed
ordinary train route now uses its actual sealed-launch factory.
Local numerical/data support, canonical effective-config handoff, actual parent
borrowers, ordered writer inventory/deferred contexts and strict Simulator cleanup
also pass independent reviews after five boundary repairs. Private Source/common-PPO/save/restore/cold integration now passes scoped
independent correctness and conformance after two repair rounds, including actual
ordinary CPU single-use and current-source Model4 CUDA returned-Parent handoff.
The generic same-host CUDA account also passes scoped independent correctness
and conformance after actual Source-funding, exception-chain cleanup and historical
path-containment repairs. It estimates managed phase demand. Actual CUDA
and process memory observations cover the recorded workloads. The
artifact-retention and healthy-empty DATA/ownership component also passes
scoped independent correctness/conformance after historical completion-schema
and protected-inventory repairs. The public CPU pruned-checkpoint case
resumes to a third committed update after actual old payload retirement.
Source review establishes that a healthy zero-frame engine cohort is
unreachable under the current paired/repeated-seed contract, with its revisit
condition in [the verification proof](design/rust-player-runtime-empty-feasibility.md).
The public Model3 and schema 6 Model4 routes pass bounded learning, save, resume
and independent Original, Replay, numeric and saved-state audits. The HPO
controller imports only qualified final-D parents for separate Fresh evaluation.
Deployment comparison and entrance recommendations are recorded with the results
and limitations in [the verification record](verification/rust-player-runtime.md).

[ADR0060](adr/0060-rust-player-journal-handoff.md) records the shared match pump's
continuous Journal handoff and full-cohort admission when all games fit the
configured concurrency limit. The writer validates the complete candidate table
against the acting participant's frame before acknowledgement. The
[CPU verification record](verification/journal-writer-cpu.md) covers the
canonical candidate-hash and Action validation copy reductions.

[ADR0061](adr/0061-native-journal-candidates.md) delegates complete candidate
validation and codec2 encoding for the shared CardInstance profile to the
original Rust StorageBundle. Python owns publication and acknowledgements.
Historical profiles use the existing Python validation. The
[native writer verification](verification/native-journal-writer.md) records
the memory lifetimes, checkpoint compatibility and collection timings.

[ADR0062](adr/0062-rust-player-owned-event-prefix.md) binds intervals in the
live native writer to its owned EventBank's existing hashes. The writer
validates and hashes each appended event. External readers and Replay
retain independent verification. The
[verification record](verification/owned-event-prefix.md) includes collection
A/B, resume, phase load, and the isolated Eager experiments.

[ADR0075](adr/0075-rust-rollout-journal.md) selects the Rust Journal writer
for the current staged-HDD Sacrifice MLP HPO6 full-wave collection. Rust
validates and acknowledges the original records, generates Journal and Replay
members, and compresses the existing GroupPack. The configured play worker
count also sets the native Journal pool size. The mailbox first attempts to
encode original records once within the recording budget. Native pending
and ACK validation borrow the actor-owned data that produced those bytes.
Collection plan creation validates worker caps and numeric costs once per
used policy label and creates each seat's context with its own sampling seed.
The live native writer holds the exclusive mailbox lease for this path and
can fall back to strict validation of the original JSON when the actor has
retired. Validation and Journal line admission precede the ACK. Episodes in a
collection share the immutable event recipe and codebook digest from the
writer workspace. Native validation also borrows the embedded frame pins and
corrected ACK recipe. SQLite submit and the independent HDD audit inspect each
decompressed Pack once and hash member slices in place. Full-wave Simulator
startup and executable attestation use the configured worker count as the
parallel limit. The match pump settles those tasks before binding the
writer contexts and starts games once in planned order. Two adjacent games
with the same complete Simulator startup and execution receipt in that wave
share one successful validation of the pinned public catalog. Each game
attests its own connection and waits within its own execution deadline.
Failed fetches leave the catalog available for the other game to fetch.
The match pump acknowledges each native terminal bundle before deferring
its checkpoint release. After the final terminal acknowledgement and
retirement of the corresponding inference routes, it releases the wave's references under the
shared Torch lock within the existing execution deadline. Release failure
blocks Source publication, and joined cleanup owns the remaining references.
The SQLite writer commits the final result controls in one transaction.
HDD promotion binds the installed files to the sealed producer and to the
descriptors held through copying and renaming. The OS writes back the
installed collection files.

[ADR0093](adr/0093-actor-owned-rollout-journal.md) selects match-task-owned
Journal validation for staged, full-wave Model5 W8 HPO6 collection with Tokio and
the explicitly selected pinned shared TestServer. The collector passes this
choice to the native writer for the wave. Each actor receives its bound Journal
after cohort registration, validates pending and ACK before continuing play,
and transfers it in its terminal mailbox entry. The native reader retains
terminal, Replay and learner evidence verification. Writer retirement waits for
the actor and mailbox ownership to end before releasing the workspace.
[Design](design/actor-owned-rollout-journal.md) · [Verification](verification/actor-owned-rollout-journal.md)

[ADR0100](adr/0100-actor-journal-cohort-registration.md) batches registration
for the v7 actor-owned lane. The cohort shares parsed declarations and one
execution receipt. The mailbox owner governs publication and readiness of
the complete cohort. Journal-only initial search state is materialized on
first use by the wire path. Actor search retains the RNG owned by the game.

[ADR0101](adr/0101-overlap-journal-and-shared-create.md) allows the same
v7 game actor to complete Create while Journal registration runs. A shared
admission signal releases Join only after the complete cohort is validated and
assigned. The original actor and managed server own cleanup of their Create work.

[ADR0124](adr/0124-native-hpo-prejoin-retirement.md) optionally uses this
prejoin window for the preceding committed generation's physical retirement.
The writer and the same-thread parent retirement share the admitted Source
account. The parent only uses the configured dedicated workspace when both
owners fit. Join follows both retirement and Journal registration. Evaluation,
pause, and stopping boundaries keep retirement serial.

[ADR0096](adr/0096-actor-journal-terminal-encoding.md) moves encoding for this
actor-owned path to the end of each game. During play the actor owns an
append-only event bank per seat and binds the candidate table, selection,
Refresh state and learner operands to the original frame owner and revision.
It admits each typed pending action before Act and checks the simulator's
response before acknowledging the turn. The actor materializes the event
prefixes, frames, candidate columns and original receipts on its game worker
before publishing the terminal. A verified candidate buffer carries its
digest, member name and recording reservation through pair commit.
[Verification](verification/actor-journal-terminal-encoding.md)

[ADR0073](adr/0073-rust-live-journal-frame-validation.md) uses the original
native pending bundle to verify shared CardInstance frames on the existing
writer thread. Journal and the persisted raw frame data use the same
verified canonical payload. The writer checks separately produced native
learner rows against that original. The historical frame-layout binding and the active
candidate/Simulator contract are checked separately. Source workspace
ownership, ordered EventBank checks and acknowledgement stay with the writer.
The [migration verification](verification/journal-native-frame.md) records
the real collection comparisons and parity checks.

Journal 6 construction validates its owned neural metadata snapshot once and
uses that result when checking the corresponding header. The common writer
uses this path for MLP, GRU, and Transformer. Reading a saved header runs the
independent metadata validation. The [combined Journal verification](verification/rust-player-sequence-hpo.md#direct-256-game-retest-of-both-journal-changes)
records the adoption evidence.

CardInstance input validation checks the writer's observation once. The
ActionOptions checks use that same record's owned snapshot and issue an
independent owned result. Public entry points still validate their incoming
observations. The [observation reuse measurements](verification/journal-observation-reuse.md)
record the scope and the matched collection results.

[ADR0055](adr/0055-owned-rust-model3-parity-validation.md) keeps frozen-output
parity as an explicit validation for ordinary Rust Model3. Its live update
uses the actual single-use Source and performs the existing admission before
optimizer work. Fresh and resumed CUDA verification cover the owned path.

[ADR0056](adr/0056-ordinary-rust-ppo-update.md) specifies the versioned ordinary
Rust Model3 PPO update settings. The saved effective config binds the paired
collection size, logical batch size, epochs, shuffle order and CUDA group cap.
The Source and cold audit use that recipe. CUDA groups reuse the Model4 planner
and packing with Model3 forward and PPO loss. The
[verification record](verification/ordinary-rust-ppo-update.md) records exact
fixed-data resume, two supervised 256-game cohorts, and 15 verified
concurrency runs. The Source workspace stays separate from the capped
saved-state scanner loan.

The standalone std-only Rust [process observer](design/rust-player-runtime-observer.md)
passes scoped correctness/conformance after original-file and ancestry-binding
repairs, with19 command-level and14 helper checks. It observes an actual command
without a Python controller or Source/termination authority. Application telemetry also passes scoped independent correctness/conformance
after diagnostic processing isolation, terminal profile-window, closed scope and
relay-observation ordering repairs. The verification record includes the
matched physical comparison, observation calibration and the per-entrance
opt-in decision.

The pure [native MLP row storage estimate](design/rust-player-runtime-native-cuda.md)
also passes scoped correctness/conformance and57 CPU checks. It compiles immutable
checkpoint-specific geometry and counts actual row inputs/aliases once, without
Torch/device access. Whole-host CUDA admission and physical capacity remain
unaccepted until their separate integration and measurement gates pass.


The [public-entry control protocol](design/rust-player-runtime-public-entry.md)
and scoped [campaign byte encoding](design/rust-player-runtime-campaign-encoding.md)
pass independent correctness/conformance after two repair rounds. Actual campaign
Store borrowers retain the supervisor OFD without unlocking it. Failed training
can return to a distinct CPU control host only after actual original retirement;
durable FAIL/disposition acknowledgment remains separate from parent release and
scientific completion. Pending terminal Stop ACKs require strict settlement then
actual EOF. An uncertain raw close never retries a numeric FD. Fixed control-only
CPU cases and fresh57 Python/3 native terminal checks pass. The subsequent
public HPO composition and supervised CUDA runs exercise those boundaries with
the actual original processes and retained receipts.

The [explicit post-host clock and launch factory](design/rust-player-runtime-public-clock.md)
passes independent correctness/conformance after one repair round. New native-only
timing variants require owner-selected P with no numeric default and preserve old
serialized shapes. Pure previews count the planned learner and G0 networks once.
The actual ordinary factory retains the original run OFD, canonical config and
clock provenance, verified installed companion and fixed venv interpreter through
sealed exec. Resume reuses every original clock bit; reconstructed inspection
wrappers cannot issue launch/companion facts. Root250 CPU checks and127 joined
C1/factory checks pass. C2c subsequently connects ordinary timed train; actual
training, capacity and adoption acceptance remain separate requirements.

The ordinary timed train route, cold scalar output, native6 planning and campaign
CONFIG/bootstrap foundation also pass independent correctness/conformance after
two repair rounds. Actual conditions identify legacy-fresh evaluation; previews
use real trial/control/selected materializations and actual published resources.
Cold result close, parent release and control close precede stdout. Canonical
pinned settings reconstruct without rereading original TOMLs; actual Store OFD
and exact original soft/hard clocks survive sealed launch. Root333 CPU checks and
scoped lint/typing pass. The explicit schema 6 route now uses the supervised
controller and existing Fresh evaluation workers. The wiring has passed
independent code review and bounded CPU checks.
Actual small two-seed public execution and completed-history resume verify
the training and evaluation admission order.

The evaluation DATA bridge has passed independent correctness and design
conformance. It checks the exact qualified training parent, prepares the
independent evaluation account and holds original inference FDs and references
before the training parent closes. Historical import uses a current actual
owner and independently rechecks the saved Original, Replay, numeric and
checkpoint chain. After a cleanup error the owners of still-live data keep
their reservations through positive retirement. The bounded public campaign
verifies this path across two successful seeds and their separate evaluation jobs.

[ADR0053](adr/0053-mlp-shared-batch-inference.md) implements the owner's
[shared MLP design](design/mlp-shared-batch-inference.md) under Simulator
072dabb section 21.1. Independent correctness and architecture conformance are
READY. The bounded comparison and full Original/Replay/numeric audits pass:
384 required HPO games, 128 near-tie confirmation games, and 32 ordinary Model3
games. HPO parents remain incomplete at D10000; this is not quality acceptance.
Shared C4/B4 is selected for the 32-game scaling preset. At matched C3, shared
mode saves memory but is about 5% slower in collection; resident presets remain
available. [The verification record](verification/ppo-shared-inference.md)
contains identities, measurements and the whole-suite baseline disposition.

One optional official TorchRL 0.15.0/TensorDict 0.15.2 service serves clean CPU
participants for HPO Model4 and ordinary Model3. Immutable checkpoint publication,
request identity/retirement, separate service custody and cold reference proofs
are explicit. The host recipe is calibrated soft planning, with documented
extreme-shape, long-run and shared-page attribution limits. Fresh external audits
may contain the recorded original pool in a caller-owned capacity loan, while
numeric reconstruction owns a separate peak; existing/borrowed pools keep their
previous custody. GRU, Transformer and formal/final-test shared serving remain
future work. Historical evidence retains its recorded contract and scope.

[ADR0052](adr/0052-owned-learner-device-allowance.md) separates the owned
learner's execution cap from its invocation's admitted device budget. Future
participant/cache/BEGIN capacity remains reserved when setting that budget;
the normal Wire7 creator checks its original lease and the child checks the
same model and limits. The group planner applies independent host-inclusive
logical and device gates before numerical work.

[ADR0051](adr/0051-resident-actor-cuda-admission.md) refines ADR0050 with a
role-specific no-grad single-participant CUDA estimate for homogeneous HPO
resident training. The pool and collector use the same device lease; active
actor host RAM and learner execution accounting have separate limitations.

[ADR0050](adr/0050-resident-training-cache-accounting.md) adopts shape-based
Model4 HPO training cache accounting (`hpo-resident-cache-envelope-v2`).
A constructing participant holds its concurrent BEGIN charge through inner
READY validation or, on failure, confirmed reap and I/O/FD retirement.
Postcommit SYNC stages one owner at a time. The legacy learner/execution
allowance and other mixed host/device estimates still need separate calibration.
The [verification record](verification/ppo-shared-inference.md) distinguishes
managed reservations from physical memory. The shared GPU service's historical
[Simulator contract handoff](issues/0011-shared-inference-participant-process.md)
is resolved; ADR0053 governs adoption and implementation.

[ADR0049](adr/0049-configurable-hpo-game-concurrency.md) accepts the owner's
request for configurable HPO game counts above two and user-owned OOM tuning.
Implementation passes independent correctness/conformance READY and root accepts
the [functional verification](verification/hpo-game-concurrency.md), including
actual CPU8-owner/4-game overlap, expanded Python/Rust receipt checks,8/16
materialization and matching native activation. Existing managed admission,
default2/4, trial1, ordinary/formal conditions and process/Source ownership
remain. All3models pass CLI validation at4/8 with16GiB managed CUDA; actual
higher-concurrency learning, performance and physical capacity remain unverified.

The owner's [2026-11-17 artifact cleanup](verification/run-artifact-cleanup-20261117.md)
retains latest PPO measurement results/support code and removes historical
models, learning originals, arrays and superseded outputs. Earlier audit and
experiment statements below remain historical; removed originals no longer
permit fresh Source/Replay verification, resume or model reuse. New configured
experiments remain supported; this is not a recurring deletion policy.

[ADR0048](adr/0048-owner-confirmed-defense-priority.md) implements the owner's
defense-priority and Rainbow-first correction under both final independent
reviews READY. Shared public response context and current rules-v2 keep the
generator/layout unchanged; Tree feature signatures change with the rule binding.
Under the owner's explicit scope, old signatures reject without compatibility
readers or data rewriting. Ambiguous public causes remain unknown and do not
certify conditional combinations. Native source-matched activation, package/
optional-free checks, Rust174PASS/13IGNORE and documented Python whole-plus-delta
evidence pass bounded acceptance in [the verification record](verification/defense-priority-owner-adoption.md).
Captured current formal/final64 acceptance and real learning remain unverified;
the original issue0010 failed parents stay unchanged and ineligible. Its separate
error-masking problem remains open; no HPO/quality or new whole-green claim follows.

[ADR0047](adr/0047-collection-cpu-investigation.md) accepts the user-approved
[bounded collection CPU/transfer investigation](design/collection-cpu-optimization.md).
The written preimplementation design is READY. Experimental P/T/H tooling passes
focused host/static and actual CUDA mechanism checks; all57actual invocations,
72fixed replay processes,15profiles and57original audits complete. Both final
independent whole-branch/evidence reviews are FINAL READY and root accepts the
[measured investigation](verification/collection-cpu-optimization.md); normal defaults, learning math,
participant/Source boundaries and Simulator contracts remain unchanged. Fixed
learner replays screen transfer variants; shared exploratory32-game blocks and
fresh confirmation/combination comparisons determine actual collection impact.
This is not production adoption or a new learning-quality/HPO qualification.

[ADR0046](adr/0046-standard-bounded-ppo-updates.md) accepts the user-authorized
[normal Model4 adoption](design/ppo-update-adoption.md): automatic MLP microbatch
and sequence shared-prefix execution with bounded frame staging for long/large
inputs. Baseline becomes an internal reference, older frozen learners stay
unchanged, and ordinary resume source identity stays strict. The user accepts
extreme-setting capacity/OOM risk; conservative caps and explicit failure stay,
without added rematerialization or fallback. Preimplementation review is READY;
implementation now passes independent correctness/conformance, focused and
normal-worker/source/native/campaign checks plus normal CUDA and streamed
long-prefix gradient checks. Normal live continuous/pause-resume execution passes
all9invocations and6strict original-parent audits/192natural games. A small
restored-input screen finds no common-path regression. Both final independent
evidence reviews are FINAL READY; root accepts the adoption, with scope and
limits in [the adoption record](verification/ppo-update-adoption.md).

[ADR0045](adr/0045-learning-update-optimization.md) accepts the bounded
[PPO update comparison](design/learning-update-optimization.md): cumulative
device metrics, immutable packing, tensor microbatches and short-history sharing
through the common trainer/network, with unchanged defaults, FP32/TBPTT and
Source/worker ownership. Independent preimplementation review is READY after
explicit aggregate batched-prefix/event memory accounting. Implementation and
experimental harness now pass both independent correctness and conformance
reviews after tensor-admission, fixture, observer-contract, path-origin,
profiling-window and summary-completeness fixes. Original350host regressions,
final67focused checks/1inapplicable skip and scoped static/import checks pass.
The84fixed updates,25profiles and18actual comparisons/strict audits pass, with
all9paired collection-inclusive improvements. The separately reviewed
[six-run diagnostic supplement](design/learning-update-telemetry-supplement.md)
closes actual CPU/memory/retirement measurement coverage while preserving the
original timing population. Its bounded observational code passes119affected
host checks, final targeted checks and a genuine CUDA worker/receipt smoke.
All24experiment parents/768natural games pass strict Source/numeric/receipt
audits, preserving2160original file instances. Both final independent reviews
are FINAL READY; root accepts this bounded comparison. That historical cohort
proposed MLP microbatch and GRU/Transformer shared-prefix with unchanged defaults;
ADR0046 above now adopts them. No quality/HPO/final-test conclusion. Source cohorts, scope and
limits are in [the verification record](verification/learning-update-optimization.md).

[ADR0044](adr/0044-inference-performance-comparison.md) accepts the bounded
[inference comparison design](design/inference-performance-comparison.md) after
independent preimplementation review. The opt-in experiment compares packing,
reuse, chunks, temporary padding, actual-path compilation and IEEE/TF32 while
retaining shared model mathematics, learner behavior and existing limits.
Experimental private tensors join resident reset verification; all cached
identities and transitions join admission. Both final independent reviews are
FINAL READY; root accepts the comparison after focused/static checks,actual
CUDA replay/profiling,18alternating trials/576natural games and18strict original/
numeric/receipt audits. Isolated reuse inference improves9.6–14.7%,but whole-run
results remain mixed,so production defaults stay unchanged. Conditions and limits
are in [the verification record](verification/inference-performance-comparison.md).
Learning quality and any later production adoption require separate evidence.

[ADR0043](adr/0043-hpo-producer-owned-data.md) records the user-approved
[producer-owned resident HPO design](design/hpo-producer-owned-data.md).
The concrete design has passed the independent preimplementation architecture
gate, including inference/resume FD isolation. Task1 capture/RAM/FD foundation
passes independent correctness/conformance after prefix-lifetime and IPC-fence
corrections.
The direct numeric6/Wire7/snapshot/actor9 components now also pass scoped final
correctness and conformance review, including actual CPU all-model lifecycles,
same-input numerical/RNG comparisons and receive-failure custody regressions.
Fresh live-registry/coordinator integration now passes both independent reviews
after shared parent admission, original retention/namespace and advisor-guided
startup-task ownership fixes. Cold resume/import, final-policy handoff and
campaign/evaluation integration also pass final independent correctness and
conformance review, including pruned-parent resume and explicit full audit.
Real two-update auditing subsequently exposes offline charge-lifetime and
zero-Act bank-identity defects. Both repairs pass independent reviews; capture
now registers the actual journal/context bank before any Act. Whole CPU6868PASS/
408SKIP and exact225module package checks pass. The first C timing population
remains ineligible. Fresh v2 all-model training/resume, CLI/evaluation and18paired
trials pass;30parents pass strict original audits and40actual job receipts pass.
Median helper wall drops64.61%/63.44%/63.22% for MLP/GRU/Transformer under the fixed
short protocol. Both final whole-branch/evidence reviews are FINAL READY and root
accepts the approved scope; no training-quality or final-test claim follows.
The new route uses explicit producer-origin versions and inference-only
actor snapshots, while retaining strict legacy/audit readers and existing learning
math/budgets. Final conditions, limits and review disposition are recorded in
[its verification record](verification/hpo-producer-owned-data.md).

[ADR0042](adr/0042-hpo-precollection-validation-reuse.md) accepts the bounded
[resident precollection validation design](design/hpo-precollection-validation.md).
Its implementation passes independent correctness/conformance reviews and whole
CPU6557PASS/408SKIP, plus Source accounting/failure/native/compatibility tests.
The explicit resident CLI path retains original historical validation across the
first three precollection checks, with fresh live guards and actual closure before
mkdir. Checks after mkdir/games stay full; no persisted authority, math or
Simulator contract changes. All10matched GPU/Simulator trials and complete
original Source/numeric/receipt audits pass. MLP3pair medians reduce second-collect
wall40.840->30.082s (26.34%) and whole2update helper119.429->107.762s (9.77%);
GRU/Transformer single pairs are descriptive. Both final independent reviews are
FINAL READY and root accepts this scope; conditions and limits are in
[the verification record](verification/hpo-precollection-validation.md).

[ADR0041](adr/0041-hpo-resident-workers-and-progress.md) accepts the reviewed
[resident HPO workers/progress plan](design/hpo-resident-workers.md).
Preimplementation, scoped and whole implementation code reviews are READY.
All3models pass actual CUDA/Simulator update/resume, D64CLI campaigns, paired
heuristic/neural comparison and independent Source/receipt/ref audits. Three
matched timing pairs/model reduce median whole two-update wall time by9–15%;
shared-device sampled peak is4.56GiB on16GB. Final CPU6510PASS/408SKIP, Rust177/
8IGNORE, Ruff/mypy/package/legacy proofs and protected originals pass. Both final independent acceptance reviews are FINAL READY, including27-parent
full-original Source/numeric reopening; root accepts the approved scope in
[the verification record](verification/hpo-resident-workers.md). Formal HPO
sizing/search, model strength and final-test evaluation remain separate work.
The explicit HPO-only path adds viewer-partitioned physical pooling, parked
update authority, immutable cache references and lock-free diagnostic progress;
existing fresh and ordinary paths retain their meanings.

[ADR0037](adr/0037-ppo-hpo-foundation.md) accepts the explicit configurable PPO
and outer HPO campaign design. Implementation and the predeclared physical
functional protocol pass under [the supplied plan](design/ppo-hpo.md). Both final
independent reviews are READY and root accepts the functional foundation. Model4 and HPO-only
inference/resume5, run5/generation4/update5/
registry4, collection6/proof3/numeric5/wire6 preserve old meanings and the eight
fixed kernel ASTs. TBPTT belongs to training/resume rather than inference identity.
The common coordinator/network and complete-original Source owners are reused;
Optuna5.0.0 is a lazy `hpo` extra. HPO evaluation/completion authority is separate
from formal/final64/Dataset qualification. Functional acceptance and limitations
will be recorded in [the verification record](verification/ppo-hpo.md).
No formal HPO, experiment sizing or strength evidence is claimed here.
Scoped implementation now accepts configurable model/numeric/artifact components,
structural lineage readers, and the Python complete-original Source/selection/
Wire6 path after independent reviews and root verification. The common HPO
coordinator/retention producer, distinct evaluation6 role and campaign/CLI
composition now also pass both scoped reviews.
Concrete [record ownership](design/ppo-hpo-records.md) and the
[two-stage native authorization](design/ppo-hpo-native-handshake.md) are reviewed.
Strict complete-panel evaluation and persistent per-user GPU admission also pass
scoped independent fix reviews. [Creation evidence](design/ppo-hpo-creation-proof.md)
uses actual owner observations, original task/event/process identities and
durable receipts; absence of a PID or lock release never proves cleanup. The
[management contract](design/ppo-hpo-management.md) remains separate from Source
qualification and is composed with the common coordinator/evaluator.
Native Source3b now passes scoped correctness and conformance reviews against a
source-matched private release/MIMALLOC candidate. Exact Hpo/PackedHpo plan5,
two-stage authorization, Python-owned learning math and generation-tagged numeric
allocation guards are implemented. Installed activation, current-source legacy
proofs and the corrected whole CPU Python suite pass for the reviewed release.
The first physical attempts expose acknowledged-save and evaluation-publication
failures, both now corrected and independently reviewed. The a02 GPU training
reaches its exact decision budget normally. The corrected a03 execution completes
all three model matrices, run/session resume, real CLI campaigns and direct
comparison; the verification record preserves the two failed attempts.

The [runtime contract](design/ppo-hpo-runtime.md) uses the common coordinator,
the caller's actual GPU job and audited ledger, original absolute deadlines,
and complete saves before per-file retention. Admission includes retained Source
memory during save/acknowledgement; HPO mutations require the actual parent-lock
owner. Evaluation references use durable acquire/release transactions. Numeric
and parent roots are currently colocated; unsupported Source/codec envelopes
are refused before GPU admission rather than silently reduced.
The [campaign contract](design/ppo-hpo-campaign.md) specifies the concrete
Optuna/CLI, final-policy evaluation and direct comparison composition. Its
implementation passes scoped correctness/conformance after fixes for the actual
collector callback contract, evaluation namespace identities across training
seeds, and complete independently derived final-D policy/registry binding.
The [acknowledged-save correction](design/ppo-hpo-native-save-transition.md) is
implemented and passes scoped correctness/conformance plus actual CPU/native
common-loop update/resume checks. It binds the actual verified learner ACK to its
SAME projection, independently verifies the complete next saved pair, and advances
only the native bridge's owned scan using the existing Rust append permit. The
failed a01 parent is preserved and ineligible. Its operational GPU ticket is
recovered only after the user's actual environment-restart confirmation; that
recovery grants no data eligibility. The source-matched native is installed with
rollback copies retained. The
[predeclared physical functional protocol](verification/hpo-functional-protocol.md)
is required before foundation acceptance.

After the user-confirmed restart, the a02 GPU training/save/Source commit completes
normally at D8. Its evaluation exposes an in-memory tuple/list publication mismatch
despite two healthy natural games. The separately reviewed
[evaluation failure contract](design/ppo-hpo-evaluation-failure-termination.md)
preserves strict persisted validation, records positive actual collector/storage/
Source/artifact/pin retirement, and allows operational termination of failed data
only while the original job capability survives. It never creates an evaluation
objective. Its old unconfirmed4868 ticket is later resolved for admission only
under ADR0038, without inventing a termination or restart receipt.

The separately reviewed [clock observation correction](design/ppo-clock-observation.md)
now uses bounded monotonic/wall/monotonic observations against the original
invocation anchor. Scheduler gaps fail as uncertainty when they prevent a useful
measurement; they cannot alone prove wall rollback. A helper-local frontier also
rejects backward monotonic observations across retries. Original deadlines and
resume expiry remain unchanged, checked wall observations retain a high-water
mark, and sampling failures follow existing owned cleanup. Both scoped reviews
are READY. Transient or masked clock steps and persisted wall-only pause records
retain the explicit limits in the design; this creates no cross-boot time authority.
Current-source CPU verification passes5592checks/341explicit skips, project static
checks, all five legacy-data proofs, exact application/native package correspondence
and installed mandatory-only CLI/baseline checks. Protected original byte/stat
identities remain unchanged. Actual a03 execution also completes124natural games,
including104training and20evaluation/comparison games, with20new normally closed
GPU jobs. Eight parents finish exactly at D8; the separate145-decision cap parent
correctly remains incomplete and supplies no objective.

[ADR0038](adr/0038-explicit-gpu-admission-release.md) subsequently accepts the
user's operational correction: an explicit operator may release one unconfirmed
admission for scheduling without claiming termination or restart. The bounded
[release contract](design/ppo-hpo-admission-release.md) preserves the same global
lock, immutable original admission, exact retry and all data-completion gates.
Possible residual contention is accepted by that decision; diagnostics never
become an automatic cleanup oracle. Implementation passes scoped verification
and both independent reviews. Root's100covering cases and project static checks
pass. The explicit operational release succeeds on the unchanged boot; all old
admission bytes and failed evidence survive. The physical protocol then completes
normally. The prior restart request is withdrawn. Exact conditions, the
prelaunch session adjustment and final audit/review limits are in the verification
record; no formal HPO sizing or strength conclusion follows.

[ADR0024](adr/0024-card-instance-simulator-v2.md) begins a separately identified
card-instance Simulator v2 migration. Contract/wire/Config/direct HTTP and pure
opaque-reference frames/layouts/tokens pass both independent reviews and scoped
acceptance, including2181whole HOST tests/55skips, Rust114/2ignored, static/old-data/
wheel/isolated-baseline checks. New generator adoption and dependent model/worker/
native/Source/learning acceptance remain closed. The owner has resolved
[issue0007](issues/0007-card-instance-v2-public-candidate-contract.md)'s public
questions; the pure rule-bound generator now passes both reviews and390affected
regressions, independent exact old-generator/small-space proofs, and an installed
optional-free wheel smoke. Config/token identities stay unchanged; the new
generator report/wire binds its explicit supplemental rule signature.
The learned-Discard runtime mismatch in
[issue0008](issues/0008-learned-miracle-discard-runtime.md) is verified corrected
in Simulator91d5926 on2026-11-04. Its distinct corrected contract/layout/profile
is now explicitly adopted alongside the preserved07eprofile, with both reviews,
551affected tests and source-matched/isolated-wheel/runtime diagnostic evidence.
Model3 shared neural kernels, component inference and format4 artifacts pass
both independent reviews and the hand3×model3 numerical/resume checks, including
27 actual CUDA cases for the preceding layout. The pilot's Guardian event
namespace omission is now repaired for the corrected layout: both reviews are
READY, with803CPU and31actual CUDA checks passing. Current token/layout signature
is ed0c6115…68002f; historical91signatures reject instead of being reinterpreted.
Corrected baseline protocol3/codec2/journal6/collection5 also passes both reviews,
the final same-condition192-game pilot (192natural/zero failures) and an independent
full384journal/Replay/4492file audit. Root accepts this baseline feasibility scope.
The two prior failed populations remain preserved and ineligible; this does not
qualify a learning Source or establish strength. The source-matched134module
wheel also passes mandatory-only installed baseline-worker checks.
Corrected neural game inference now also passes both reviews and all six real
MLP/GRU/Transformer×CPU/CUDA conditions (12natural games), plus a complete24journal
audit and source-matched135module wheel/mandatory-only baseline checks. These are
initial-policy inference results and do not establish training acceptance.
The later §16 Source/numeric4/lineage3 implementation now passes both independent
reviews, focused actual CUDA checks and all six MLP/GRU/Transformer×CPU/CUDA
inference conditions with CUDA learner: continuous2 and pause1→resume2 each
complete32natural games. CPU-learner, direct and DeepSets real MLP smokes also
complete16games each,432natural games/27actual updates overall. Ten final audit
receipts pass, reusing the independently completed12parent Source validation and
refreshing sealed originals/numerics, six saved-state reports and three extras.
Independent game trajectories have different first-batch candidates and fail
final-state equality; this failure is preserved. Separately predeclared same-input
controls restore G0 and replay each reference's two verified numeric batches:
all234MLP/250GRU/362Transformer saved final arrays match exactly, including named
Adam/CPU-CUDA RNG. Reviewed helper scalar/PCG/derived-buffer checks also pass;
final auditors rehash persisted arrays without rerunning numerical learning.
Root accepts scoped Python runtime/resume, not independent trajectory determinism,
formal Source qualification or strength. The137source freeze is complete.
Native lifecycle/provider fixes pass both independent rechecks; the private
release candidate also completes MLP CPU/CUDA inference with CUDA learner,
continuous2 and pause1→resume2:128natural games/8updates across four parents.
Root's four complete-original Source checks and two saved-state audits pass;
both same-input controls have60G0/234G2 persisted arrays exact. This accepts
the scoped native PPO runtime. The candidate remains private; installed ELF
is unchanged. Tree3 pure features, fixture Source/Dataset3 and artifact4/fresh
component fitting pass both reviews after full-Booster/terminal-release fixes.
The durable default component fit uses96train/192validation rows and retains30
of500configured rounds. The private native fixture-token diagnostic also passes
both reviews,194FFI cases and68Python-reference cases; its marker stays absent.
The scores-only Tree worker and SAME fixture-owner native adapter now pass both
reviews after pair/provenance, joint-admission and close-health fixes. The staged
full288episode pipeline agrees on raw/persisted/features/native/facade scores.
The durable outer acceptance now passes all288episodes/576full score rows,
279healthy retired workers and ordinary Source closure before publication;
fixture origin remains unqualified and capability activation remains pending.
All512 performance inputs and weights are frozen; read-only admission passes
all12cohorts. All four ordinary CPU conditions pass all512samples, zero failures
and two workers: p95=64.798ms MLP,64.827ms GRU,64.545ms Transformer and76.756ms
Tree. Root's complete saved-table/input/own-prefix/quantile/reap audit passes.
The separate all512original-table diagnostics and saved-input/token/vector
reconstruction audit also pass: MLP/Tree exact, GRU/Transformer maximum
4.76837158203125e-7 under unchanged1e-5tolerances. Final combined checks and the
remaining production interfaces stay pending.
The first formal Python-control/owner increment also passes both reviews and
156controlled tests. Its native formal parser/retained-parent increment now
also passes both reviews after primary-error, preallocation and uncertain-lock
retirement fixes;247bounded MAIN checks pass. The separate formal marker remains
absent pending activation. Actor64 Python interfaces now pass both independent
reviews and351MAIN scoped checks/Ruff/mypy152after early-admission, protected
diagnostics and repeated-mutation growth fixes. Native Actor64/solo-parent
forwarding now also passes both restricted independent reviews and341MAIN
checks/Ruff/mypy153. The separate role markers stay unpublished; positive FFI
through a genuine formal parent is NOT RUN. Guarded Python GameTree3 runtime
also passes independent correctness/conformance and185MAIN checks/Ruff/mypy155,
including original Config goldens. The separate original-history/resource seam
also passes both reviews and183MAIN checks (11optional skips), Ruff/mypy156.
It preserves actual parent/Source/custody identity, recorded16 and final64
original DTOs, and explicit joint E/S0/F/A plus B/L resource accounting.
Actual qualified gameplay remains NOT RUN. Dataset3/shared-fit, CLI and native
Tree RAW now pass both final reviews and318combined Main checks/Ruff/mypy157.
Dataset cleanup retires unbound loans through their actual parent; homogeneity
compares complete hardware and source/runtime identities with only the approved
per-parent exclusions. Five structural native capabilities now pass both delta
reviews and are installed from the source-matched release/MIMALLOC wheel.
Final whole pytest passes4034checks/183explicit skips, full Ruff/mypy157, Rust147
with4explicit ignored tests, and43separate actual CUDA checks. The five full
legacy corpus/index/saved-PPO proofs,29,838original byte/stat checks, application
and native package correspondence, and mandatory-only baseline startup pass.
Installed identity and47live capability/refusal checks pass; old target ELFs
and the prior-absence rollback plan are retained. Root accepts the migration's
implementation and scoped acceptance; formal execution/real-source fitting,
comparison, HPO and final-test evaluation remain deferred.
The genuine formal-parent/final64 four-method FFI success remains explicit
coverage debt, to be exercised on the first genuine formal parent before a
formal end-to-end acceptance claim. Structural markers grant no Source authority.
ADR0024§18.2 separately pins
reachable formal-parent/64validation/qualified Dataset3/GameTree3 interfaces;
formal experimental execution stays deferred.
Exact conditions are in the [new ledger](verification/card-instance-v2-adoption.md).
Legacy and ADR0023 engineering identities remain unchanged; historical evidence
below does not qualify the new contract.

[ADR0023](adr/0023-structured-encoders-and-diverse-search.md) adds an explicit
model/actions-v2 path. Accepted engineering components include immutable own-view
frames/event banks, compact diverse candidates, exact deterministic tokens,
configurable state/hand/interval-event encoders, all three PPO numerical learners,
factorized chunked scoring, sharded inference/resume artifacts, protocol2
participant workers, Journal5 transactions, Environment/CLI composition and
original-file-validated structural component Source projection.
PyTorch owns the learned encoders and runs on the configured CPU or CUDA device.
Legacy configuration, records and model paths retain their original meanings.

The [owner confirmation](contracts/owner-20261101-utility-and-repetition.md)
changes proposed miracle repetition and partly clarifies utility singletons.
Current v2 components bind the explicitly versioned engineering-only subset;
game proposals require distinct actual references and at most18possession slots.
128-position capacity remains explicit synthetic component evidence. The
Simulator's normative identities remain unchanged. Public real-I/O and qualified
source/fit entry points reject the engineering profile before Simulator activity.
Unresolved public rules and normative/binary adoption are tracked in
[issue0005](issues/0005-public-utility-action-semantics.md).

A late information audit finds that the first62-field structured aggregate omits
public definition counts and actor-specific sums from the plan's existing history
aggregate. [Issue0006](issues/0006-structured-history-aggregate-preservation.md) and
ADR0023§24 require a corrected exact aggregate with explicit current/historical
descriptors. Corrected376 consumers and recorded-only62 compatibility pass both
final reviews,35CPU/6CUDA integration conditions and the final scoped checks;
all three corrected512decision CPU panels pass the component goal. Earlier
numerical and performance results below remain62-field component evidence and
cannot qualify the corrected model. Original component fixtures are preserved;
model1 semantics and the separate public-rule gate remain unchanged.

The accepted b31043e milestone has1460Python PASS/46SKIPPED,13separate CUDA PASS,
exact old configuration/data checks and an isolated Python wheel baseline-worker
smoke without optional dependencies. The later structural Source/startup-ownership
increment passes306related CPU tests,3separate CUDA worker checks and independent
correctness/conformance reviews. Full Ruff and mypy pass for101source files.
Whole-project/wheel results above precede that increment. The later S2 sealed
artifact/Generation2 metadata and owned-retention increment passes177selected
tests and both independent reviews; its Source inventory follow-up passes186
selected regressions and10NumPy-only metadata checks. Full Ruff/mypy pass for
103source files. S3a numerical wire3/process ownership, lifetime CUDA envelopes
and versioned labels also pass both reviews,154related CPU tests/3skips and3actual
CUDA model lifecycle/resume checks; current full Ruff/mypy pass for105source
files. S3b1 recorded Source↔numeric correspondence, retained snapshot context and
joint I/O admission pass329selected regressions and both reviews; current full
Ruff/mypy cover106source files. S3b2 connects the common PPO coordinator to
Generation2 and wire3 using unpatched public guards and a private FakeHTTP
component seam. Both independent reviews are READY; its complete CPU module
passes35tests and its actual CUDA learner/CPU-or-CUDA inference resume matrix
passes6conditions. Full Ruff/mypy cover107source files. Later corrected history
and metadata-only Native C2a acceptance covers109source files,94Rust tests/2ignored
and57native diagnostic cases. Installed native remains unchanged and full
structured markers are absent pending C2b staging.
The later C2b1 owned Journal5/column/raw-token diagnostic also passes both reviews,
76new cases,133root native cases and97Rust tests/2ignored; full markers still stay
absent until C2b2 typed staging/authorization/publication is accepted.
The frozen C2b2 bridge now passes both independent SOURCE reviews,31bounded
Python cases,110Rust tests/2ignored and Root's two current-candidate native
common-loop/update/resume cases in124.00s. All five original legacy corpus/index/
saved-PPO proofs and the46-file wheel/sdist/source check pass. Storage admission,
early private spool retirement and recoverable shutdown ownership are verified.
Capability/default-dispatch and real late-Source-mutation checks pass2cases,
with77diagnostic regressions and a verified metadata-only activation rebuild.
Root accepts C2b2; installed native is unchanged. These are FakeHTTP/component checks with
qualified=False, not real Simulator or model-strength evidence.
The C3a deterministic Tree2 config/rows/toy schema3/CPU policy/worker/Journal5 and
native RAW-role increment is also accepted after both final SOURCE reviews,
47Tree2cases/351relevant regressions/112Rust tests(2ignored), Ruff/mypy114 and
old12config proofs. Its fixed512decision CPU panel with an explicit synthetic
500-tree model has p95=99.066ms; package/source and independent input/quantile
audits pass. Component origin stays immutable and no trained/Source authority is
implied. C3b's exact design is reviewed under ADR0023§§28–30: a separate native
TreeDatasetSession owns complete original parents and final validation sources;
actor-only validation uses the same participant ledger without a resident learner.
Selected Tree rows are reconstructed from raw facts, and those source owners stay
open through fitting and final rechecks. Trained provenance requires a healthy
paired request/completion/artifact bundle independently of input qualification.
C3b1 original-source Dataset2 and actor-only validation are accepted after both
final SOURCE reviews,226affected Python tests/113Rust tests(2ignored), Ruff/mypy117
and Root's50-file native package proof. All9cohorts and512selected facts/features/
natural labels match the Python reference; all192validation games, including
32zero-endpoint games, remain in the population. The durable component archive
retains2572unchanged original files. C3b2 source-backed CPU LightGBM fitting,
immutable trained provenance, explicit paired bundle/root routing, trained
participant/Journal5/RAW metadata and owned completion/copy rollback are also
accepted after both SOURCE reviews and actual512-row/default/asymmetric fits.
The final whole CPU/native run passes2026tests/89skips, with a separate81-case
trained-consumer run; the final toy-compatibility delta passes73affected cases
and53config checks. Rust114tests/2ignored, Ruff/mypy120, all five old-data proofs,
native/Python wheel checks and an optional-dependency-free installed baseline
smoke pass. The verified native wheel is installed with an exact rollback copy;
the separate baseline environment contains no optional learning/native packages.
All v2 experiment artifacts retain their engineering-only classification.
Qualified real-game acceptance remains blocked by issue0005. No real v2 experiment or full-plan
acceptance is claimed. Milestone scopes, overlapping historical counts and
remaining performance/experiment checks are in the
[verification ledger](verification/structured-encoders-and-search.md).

[ADR0022](adr/0022-gru-transformer-ppo-plan.md) implements GRU/Transformer PPO
with full own-decision history (up to1024), participant-local bounded hidden/KV
caches, and Config sequence_length32(default,1..1024) for detached-prefix TBPTT.
Endpoint loss/episode GAE, source visibility, safe artifacts, native model-capability
preflight and normal-boundary resume preserve the existing ownership. Source
reviews are READY;891Python/20separateCUDA/93Rust tests and old-data/wheel checks
pass. Corrected2GiB/16MiB typed-reader real smokes complete128natural games with
exact continuous/resume states; earlier8GiB legacy smokes remain preliminary.
Sixty fixed-input comparisons report cached forward benefits and CPU-faster update
on the small fixture, with no long-window/strength claim. Both CLI presets and the
tested three-model native wheel are available. Final acceptance is recorded in
[sequence verification](verification/sequence-ppo.md); formal campaigns and final
test remain separate.

[ADR0021](adr/0021-measured-single-worker-optimization.md) Stage1 removes only
the typed Journal's separate reserved-key scan, using existing closed DTO/key
decoding. Generic Value retains its guard. Independent design/source/result
reviews,92Rust/11standalone/106native Python tests and five full source/index/
savedPPO proofs pass. All12same-campaign commands pass; one-worker whole median
22.554->21.609s (4.19%), five paired wins and lower reported CPU. Peak RSS median
rises9.92MiB, maximum1.77MiB; unchanged managed1531.02MiB/scratch1770.07MiB and
Config budgets. Root accepts that measured tradeoff; ranges overlap and other
worker speeds are unmeasured. A separate bounded Record-capacity candidate passes
all proofs but is3.55%slower, losing all5pairs; independent audits support rejection.
Only its source changes are removed, exactStage1restored, and tested38ad8a23/
sourcef98b0312wheel installed with verified2ed57rollback copy/CLI/model checks.
Duplicate-Schema compare-deserialization and typed
Replay are deferred after notifying the user of their larger implementation
scope. [Verification](verification/single-worker-optimization.md).

The preceding [single-worker allocation analysis](verification/single-worker-bottleneck-analysis.md)
kept productionfaf71b/main2ed57 unchanged at capture time. Seven exact-output commands and current
CPU profile pass independent safety, fidelity, arithmetic and report reviews.
The private scan observes140,148,348allocation-producing requests; Replay has
71.28%of requests (not CPU share), and Schema scopes18,550,112including terminal
observations. Record/Event capacity growth is measured, but no reserve/arena/
parser/format optimization is adopted. Counter-request, CPU-suffix, liveness,
overhead and scope limitations remain explicit in the verification record.

[ADR0020](adr/0020-owned-episode-pipeline-pool.md) accepts the design for one
owned scoped Rayon pool per scan, with complete worker-local episode processing
and bounded ordered coordinator commits. Source/failure reviews,89Rust tests,
826Python tests and both fixed recipes/index/savedPPO1/4proofs pass. All48same-
campaign before/after commands and independent arithmetic audit pass: whole
medians1/2/4/8before22.721/19.641/16.310/14.406s, after22.688/14.857/10.906/8.794s.
Root retains the combined change: no meaningful1worker gain,24.36/33.14/38.96%
at2/4/8with explicit reportedCPU and memory costs. After8maximum RSS512.72MiB,
managed1677.34MiB under unchanged2GiBpolicy; defaults stay unchanged. Exact
tested2ed57a31/sourcefaf71b33wheel is installed with verified97f1rollback backup.
[Verification](verification/episode-pipeline-pool.md) keeps phase-version, CPU-
accounting, sampling, provenance and failed-cleanup limits explicit.

The [final-runtime scaling/function investigation](verification/final-preprocessing-scaling-and-profile.md)
compares unchanged source d5090c41/release-mimalloc97f1at1/2/4/8workers:
whole medians22.599/19.242/15.907/14.362s, maximum self RSS346/396/432/507MiB,
all24original-output/source/lifecycle/ledger checks and independent audit PASS.
Eight is9.71%faster than four with75.35MiBmore maximum RSS; defaults stay unchanged.
Separate source-identical debug2captures and versioned observed-suffix analysis
locate validation/presence/event checks and Replay/Value-tree/allocator destruction.
Filtered sampled CPU, incomplete coverage and overlapping owners are explicit;
no pool, validation shortcut, source-format or runtime change is adopted here.
Design, harness and final correctness/conformance reviews are READY.

[ADR0019](adr/0019-sequential-preprocessing-optimization.md) Stage1 adopts one-pass
typed history aggregation. All numeric/index/PPO proofs and826Python tests pass;
independent reviews accept12controlled commands: wholewall20.60->17.69s (14.15%),
feature/spooling4.84->2.01s in actualmedian trials. Maximum RSS431->457MiB, median
peak420->422MiB; Config budgets unchanged. Later stages remain separately gated.
[Verification](verification/sequential-preprocessing-optimization.md).
Stage2 retains a small local removal of adjacent history checks:16.972->16.729s
(1.43%), all five alternating paired/target-phase wins, exact outputs and guards.
Whole ranges overlap; no generalized or physical CPU improvement is claimed.
Stage3a shares equal, strictly decoded schema trees within each borrowed Input.
Both fields still deserialize normally; only shared immutable shape validation
and retained storage are reused. Under the user-authorized competing workload,
whole median19.770->19.094s (3.42%), with five paired wins; median peak RSS
428.73->394.38MiB. All output proofs,826Python tests and independent reviews pass.
This is evidence under shared load; uncontended performance remains unmeasured.
Stage5a retains bounded participant-file parse tasks, with the same read settings,
worker caps, raw owners and ordered validation. Shared-load whole median improves
19.261->18.735s (2.73%); parse median4.409->3.447s (21.82%). Reported CPU rises
1.54%and median peak RSS18.12MiB; maximum/retained memory stays similar or falls.
All826distinct Python cases,81Rust tests and five real-data proofs pass; independent
reviews accept this explicit tradeoff. No persistent pool or line streaming is
introduced. Stage4 persisted history migration is conditionally skipped for the
immutable current corpus; future versioned formats/prefix reuse need separate gates.
After all comparisons, the exact accepted release/mimalloc wheel97f1b509/source
d5090c41is installed into Bots.venv with no dependency changes. The historical
32e3ad68package/metadata is backed up; fresh identity/capability and optional-free
CLI startup checks pass. Reader/worker Config defaults and resume guards remain.

A subsequent [root-cause investigation](verification/preprocessing-root-cause.md)
keeps production unchanged and separates graph/task supply, repeated input/history
work, clock-check counts and scoped I/O from proposed pool/streaming remedies.
All11diagnostic captures preserve original outputs. CPU-time API sensitivity and
partial instrumentation scopes remain explicit; no optimization is adopted.

[ADR0018](adr/0018-bounded-parallel-borrowed-journal-parsing.md) accepts the design
for bounded scoped-worker Journal parsing with ordered consumption and unchanged
Config budgets. Source reviews,826Python tests, complete corpus/index and saved
PPO parity pass. All48controlled measurements and independent arithmetic audit
pass: median wall25.43/23.19/19.79/18.02s at1/2/4/8workers;4/8reduce16.14%/20.37%
versus same-worker serial parsing. The1-worker cost rises1.14%; peak RSS grows
to378/382/420/502MiB under the unchanged2GiB soft budget. Defaults/main wheel
remain unchanged. [Verification](verification/parallel-borrowed-journal.md) also
separates dispatch/join from validation and documents short-thread profile limits.

A subsequent [isolated8/16/32parse experiment](verification/journal-parse-scaling.md)
holds read workers4 and resident episodes32 fixed. Parse medians2.264/1.926/1.859s
show diminishing gain:16to32 saves3.45%, with higher CPU and command peak RSS.
The private release harness preserves the parser/scheduler and does not introduce
an independent production parse-workers Config or an end-to-end speed claim.

[ADR0017](adr/0017-combined-borrowed-journal-practicality.md) implements a verified
opt-in mimalloc/borrowed-Journal candidate. Scoped ownership, complete typed
semantic/feature parity, saved PPO inputs, lifecycle checks and all48actual-path
measurements pass independent acceptance. Medians25.34/24.03s at1/4workers reduce
21.35%/12.26% versus mimalloc+legacy; kernel RSS maxima349/368MiB. Production
defaults remain unchanged. Evidence: [combined practicality](verification/combined-borrowed-journal.md).
Current [stage/function profiles](verification/combined-borrowed-profiling.md)
separate the ordered Journal parse/validation stage (about10.15s) from decoder
wait/merge, and retain release-symbols CPU traces with explicit unwind limits.

[ADR0016](adr/0016-staged-preprocessing-optimization.md) accepts isolated
allocator and typed-Journal experiments (stages0–2); production adoption remains
a later decision. Independent design/code/measurement acceptance is complete:
mimalloc reduces whole preparation28.7%/10.3% at1/4workers; borrowed typed Journal
lifecycle reduces32.1% in the standalone experiment, with0newreal-data rejections.
The latter does not prove production feature-array or end-to-end equivalence.
Measurements and resource tradeoffs are tracked in
[staged optimization verification](verification/staged-preprocessing-optimization.md).

[ADR0015](adr/0015-complete-wall-attribution-and-worker-scaling.md) adds reconciled
exclusive coordinator/Python wall ledgers and decoder-worker observations, with
closed1/2/4/8 support. Design/correctness/conformance reviews and runtime acceptance
are complete. Three-rotation whole-workload medians49.21/36.85/32.32/31.18s use
unchanged2GiB/16MiB budgets and identical outputs. Presets remain1/1; four workers
balance time/resources and eight is fastest in this corpus. Exclusive scan and
Python construction ledgers reconcile exactly; temporary release accounts for
about6s of single-worker scan time. Legacy summed worker times remain nested
diagnostics, not a wall partition. Logical slots/active job overlap are distinct
from persistent threads/CPU utilization. Fork/window/join, ordered serial feature
processing, shared quotas and publication ownership remain unchanged. Evidence:
[wall attribution and scaling](verification/wall-attribution-and-worker-scaling.md).
An unchanged-source release/symbols diagnostic now adds
[function-level CPU profiles](verification/function-profiling.md). It identifies
JSON allocation and document-release allocator costs with caller-filtered stacks;
sampled CPU estimates are distinct from elapsed/I/O-wait measurements.

[ADR0014](adr/0014-bulk-numeric-io-and-episode-lookups.md) adopts bounded bulk
f64/i64 I/O and per-collection episode indexes. Design and code-conformance review
are accepted; whole769Python tests, both frozen recipes/index and saved PPO
ingestion PASS. Whole-preparation median46.43->46.05s is less than1% difference;
current16/64-game collections do not show a substantial overall speed gain.
A small private helper uses safe
bytemuck views on little-endian hosts and a portable bounded fallback; destination
buffers remain initialized and leased. Local borrowed indexes replace repeated
manifest/schedule/health/ordinal scans, with original order and health gates
preserved. Evidence: [bulk I/O verification](verification/bulk-numeric-io-and-episode-lookups.md).

[ADR0013](adr/0013-standard-json-limits-and-sort-contracts.md) further simplifies
JSON parsing and records sort tie contracts. Design and independent code reviews
are accepted; whole769Python tests, both frozen recipes/index and saved PPO
ingestion PASS. Paired median50.26->46.72s, about7.05% reduction. Standard Serde recursion
replaces the custom990-depth and global4300-digit passes/setting. Only the actual
reserved-number-member guard remains. Catalog lookup now borrows Serde's map
directly. Current evidence is in
[JSON and sort verification](verification/json-simplification-and-sorts.md).

[ADR0012](adr/0012-serde-json-and-coarse-resource-admission.md) records the
user-authorized production Serde migration and generic-code cleanup. Its design
and final independent correctness/conformance reviews are accepted. Full tests,
both frozen feature recipes/index and saved PPO ingestion pass; three paired
preparations improve median94.25s to50.81s (1.855x), with RSS376.1->404.6MiB.
JSON uses Serde Value/Map/Number and coarse document/file estimates;
numeric export leases, source/learning boundaries and cleanup ownership remain.
The custom parser/AST, open-address source index, heapsort copies and fine decoder
profiler are removed from the new source. Current acceptance evidence is tracked
in [Serde adoption verification](verification/serde-json-adoption.md).

[ADR0011](adr/0011-native-preprocessing.md) specifies the user-approved migration
of offline preprocessing and PPO post-collection ingestion to a common Rust core.
Its initial implementation and correctness/conformance reviews were accepted;
ADR0012 supersedes its JSON allocation/parser and fine-polling decisions.
Full-corpus/index equivalence, installed wheels,751Python/31Rust tests, three
paired preparations (2.682x), an exact reference fit and real CUDA pause/resume
checks pass. Python remains the learning authority. Target PPO/fixed-LightGBM
presets select Rust; dataset CLI selects a native preprocessing preset explicitly.
Live participant worker migration remains a separate completion unit. Measured
scratch/write traffic increases; see [native verification](verification/native-preprocessing.md).

[ADR0010](adr/0010-budgeted-preparation-and-encoding.md) specifies budgeted
offline preparation and per-decision feature reuse. Implementation, independent
reviews, paired wall/CPU/memory/storage measurements and exact output equivalence
are accepted. The two remaining fits are complete; the prior four fits and frozen
dataset remain unchanged. Its historical native feasibility screen retained Python;
ADR0011 supersedes that implementation choice after broader native verification.
See the
[performance verification record](verification/budgeted-preparation.md).

[ADR0009](adr/0009-catalog-v2-simulator-adoption.md) adopts the new Simulator
Magical Stick payment/zero-attack contract and catalog v2. Independent design
is READY; implementation verification and fresh experiments have advanced through
three completed PPO parents, final validation, frozen data and all six fits.
Current evidence is [catalog-v2 adoption](verification/catalog-v2-adoption.md).
The earlier blocked experiment below is historical and remains wholly ineligible.
Existing v3 singleton candidate forms, encoder signatures and JSON schemas
remain unchanged; revised revision/catalog identities reject old formal sources
and checkpoints. The frozen old reader retains historical pilot verification.
Catalog retrieval uses the pinned version; sticky connection failure is checked
again after a probe response before publishing cached readiness.

The user's 2026-10-28 CUDA MLP PPO/generation/fixed-data plan is accepted in
[ADR0008](adr/0008-mlp-ppo-generations-and-fixed-data.md), with independent
design READY. It extends the baseline below with an owned numeric learning
child, CPU participant inference, whole-run offline eligibility and original-
deadline batch-boundary pause/resume. Independent design, correctness and final
implementation conformance reviews are READY. Component verification has passed.
The real two-update/explicit-resume smoke passes with exact continuation.
The formal comparison is blocked after a failed seed-17 parent by the
[zero-MP dynamic-weapon target contract](issues/0004-zero-mp-dynamic-weapon-target-contract.md).
That entire parent remains ineligible; later seeds/dataset/real LightGBM fits
are not run. Current
evidence is in [MLP PPO verification](verification/mlp-ppo.md). Historical
Phase 4 and pilot results below retain their original scope and identities.

The user's updated Simulator contract authorizes acting-player ActionOptions
atomic hints. [ADR0005](adr/0005-authorized-atomic-action-options.md) is accepted
after independent design review and supersedes the earlier blanket prohibition.
Its implementation uses actor-scoped, same-revision snapshots with journal/
derived schema 4 and policy input `player-atomic-options-v1`. Independent
correctness and conformance reviews are READY; live verification and pilot
evidence are recorded separately. SequenceOptions and
rejection-derived inputs remain excluded.

The source of requirements is the user's implementation plan (2026-10-27).
The first acceptance unit is Phases 0–3: configuration, simulator lifecycle,
public candidate generation, baseline play, journals and fixed evaluation.
Phases 4–9 are subsequent units gated by evidence from this foundation.
No training or integration success is implied by this design.
Initial architecture review: READY from `bot_architecture_reviewer` on 2026-10-27.
Phase 0–3 foundation is implemented. Independent final correctness and conformance
reviews are READY; see [current ActionOptions verification](verification/action-options.md),
[coverage history](verification/coverage-followup.md) and
[initial verification and phase gates](verification/phase0-3.md).
The old observation-only evaluation had 4/12 rejections. With authorized atomic
hints the fixed 12-game evaluation is clean. The first frozen 192-game pilot
recorded 182 natural games, 9 unsupported buy-control states and one omitted
dynamic-weapon singleton. The latter is fixed in generator v3; the whole failed
pilot is retained and remains ineligible. The corrected-contract pilot described
below now passes provisional feasibility. The original Phases 5–9 were outside
that acceptance; ADR0008 now implements the MLP PPO/generation/fixed-data subset.
ADR0022 implements GRU/Transformer after that acceptance; final-test evaluation
remains future work. See the
[current verification](verification/action-options.md).
Phase 4 implements [ADR0006](adr/0006-lightgbm-action-value.md): native
CPU LightGBM action scoring, versioned public encoders, checkpoint inference and
gated fresh training. Independent final reviews and verification are recorded in
[Phase 4 verification](verification/lightgbm-phase4.md). The preserved original
failed pilot cannot authorize a real-data fit; explicitly synthetic component
verification is permitted by the implementation plan.
The user now authorizes the corrected Simulator integration and fresh evaluation/
pilot. [ADR0007](adr/0007-staged-buy-contract-adoption.md) has independent design
READY: a narrow resolving/buyer input condition, new revision/spec snapshots and
inference schema 2 bound to gameplay identity. Implementation and independent
final reviews are READY. Fresh evaluation is 12/12 natural, and the complete new
pilot is 192/192 natural with no rejection or health error. Recomputed feasibility
from all 384 participant journals passes; 2,982 accepted decisions include 26
purchase choices. This is provisional execution feasibility, with no real-data
fit or model-quality evaluation. See
[adoption verification](verification/buy-contract-adoption.md). No old outcome
or dataset is reinterpreted.
The [rejection diagnosis](issues/0001-public-observation-legality-investigation.md)
now explains the four cases as a protected-discard rule absent from the public
normative text and attribute-incompatible defenses with insufficient permitted
explicit context. No instance-ID mapping defect was demonstrated. The updated
authorization resolves atomic availability through ActionOptions without extra
opponent catalog access. The [Simulator handoff](issues/0002-learning-contract-handoff.md)
retains historical findings and the remaining normative documentation task.

Coverage follow-up: [ADR0003](adr/0003-episode-closure-projection.md) is implemented.
It separates raw simulator lifecycle Aborted from projected
turn-limit truncation, records a diagnostic abort reason, and introduces journal/
derived schema 3 with an explicit end-projection version. ADR0005 supersedes
that storage/input boundary with schema 4; schemas 1–3 remain
historical and must not be reinterpreted. Final correctness and conformance
reviews of this follow-up are READY; the schema-2 history is retained in ADR0002.
The test-driven CLI cancellation fix must wait for already-owned active groups'
bounded cleanup before returning, including when queued semaphore waiters cancel.
This restores the existing coordinator ownership, not a new concurrency layer.
[ADR0004](adr/0004-coordinated-cancellation.md) clarifies the late/repeated
cancellation case: every exceptional path drains owned tasks, including child
TimeoutError. Nominal cleanup expiry is recorded once as unsuccessful; joining
continues without new work or resetting deadlines under the existing OS/I/O debt.

Simulator pin: `ffcffa0966dbf6d7ce1d982f4ee6444e291d42d6`; HTTP `/v1`,
`true-match-1v1-v1`, Observation `"1"`, Action metadata `1`, TestServer info `1`.
Catalog: `public-ja-v2`, schema `1`, locale `ja`, 296 definitions,
SHA-256 `481ddfb0c068a1d2aaaf2dbcb6a5b4bd04396dfcc5c995e14e47b71222b6a51d`.
Record actual code revisions, dirty state, and binary hash, without claiming a
prebuilt binary was produced from the current source. Simulator owns final
legality and transitions; this task must never modify it or copy its engine.

Provenance amendment reviewed READY on 2026-10-27: `server.simulator_revision`
declares the supported contract pin; optional origin-relative `server.source_dir`
verifies local Git HEAD before startup. If configured but unavailable/mismatched,
reject; if absent, source revision/dirty are unknown and declaration is unverified.
Moved prebuilt binaries and external HTTP do not require a source checkout or a
particular binary directory layout. External mode never inspects/owns the binary.
Checkout HEAD never proves binary or installed-wheel build identity.

Normative sources in `../GodFieldSimurator/docs/spec/`:
`07-external-interfaces-adapters.md` §§9–15,21.1,46;
`10-cli-client.md` §3.1 (Rust typed metadata dialect);
`01-server-spec.md` §§26–27; `05-observation.md`;
`09-gameplay-rules.md` §§9–18; `06-persistence-history.md` §§28.6,28.11.
Wire DTOs may resolve representation details; no engine dependency is allowed.

## Responsibilities and dependency direction

| Package | Responsibility | Dependencies |
| --- | --- | --- |
| `gf_common` | JSON-safe domain types, protocols, public action space, lazy search, pure scheduling | stdlib, NumPy |
| `gf_simulator_client` | validated HTTP, attestation, subprocess/game ownership, worker transport | common, httpx; v2 stdlib-only model binding/config/cost metadata |
| `gf_training` | journals/projection, split/feasibility, owned numeric training, generation lineage and frozen datasets | common, model adapters, optional PyArrow; shared client.structured_resources owner, corrected-runtime preflight-only client.card_instance_runtime, and the private component-diagnostic Tree scores facade |
| `gf_evaluation` | paired scheduling, aggregation and costs | common |
| `gf_models` | participant-local policies, common encoder/config/artifacts, trusted shared MLP row scoring/immutable registry and allocator wrapper | common, lazy extras |
| `gf_cli` | strict config, composition, commands, manifest | application packages |
| `gf_native` (optional Rust extension) | Serde offline parsing/structural validation, fixed feature kernels, typed staging/index columns and numeric capacity/document-admission leases; ADR0054 adds own-view v5 policies, bounded array-serving/RNG dispatcher and common external-HTTP/game actors with A/B scheduling | Rust crates, Serde, PyO3, rust-numpy, Tokio/reqwest; no Simulator engine, upper Python package or learning dependency |

The existing `godfieldbots` entry point becomes a compatibility wrapper.
Common never imports upper layers. Models never handle HTTP or management
configuration. CLI constructs concrete policies/environments for evaluation.
A bounded v2 exception lets training import the one stdlib-only
`gf_simulator_client.structured_resources` ledger/learner reservation shared with
participant workers. That resource module adds no HTTP, environment or transport
dependency and no reverse resource-module dependency. Revisit its location if additional
unrelated consumers appear or that module gains client I/O dependencies; do not
duplicate the ledger or introduce a process framework to avoid this narrow edge.
ADR0024§18.6 adds one separate component-diagnostic edge from
`gf_training.native_card_instance_fixture` to
`gf_simulator_client.card_instance_tree_scoring_worker`. It composes the accepted
scores-only child facade for original-fixture parity, with the SAME Source and
paired-model owners retained by the controller. This imports no HTTP client,
Environment or game orchestration into training and grants no Source/fitting/
game-policy authority. Revisit placement if another independent training workflow
needs that transport or the facade gains management/game responsibilities; do not
duplicate its process/reap protocol inside training.
Runtime is CPython 3.14, GIL enabled, uv; baseline dependencies httpx/NumPy.
ADR0053 adds a narrow production process-facade edge from the training
coordinator to `gf_simulator_client.shared_service`. Client code retains broker,
socket, relay and process retirement I/O; training retains committed checkpoint
publication and service-shaped reference transactions. This imports no HTTP or
Environment into training. Model code has no reverse dependency on the training
controller. Revisit the facade placement if unrelated consumers or HTTP/game
responsibilities enter it; do not duplicate its lifecycle protocol.

Extras are `data` (PyArrow), `lightgbm`, mutually exclusive `torch` (CPU) and
`torch-cuda` (cu132), and `hpo` (Optuna5.0.0); dev is pytest/ruff/mypy. NumPy is pinned to 2.5.4, Torch to
2.14.1 and torchvision to 0.29.1. PyTorch indexes are explicit; baseline
dependencies continue to resolve from PyPI.
Optional libraries must not load for baseline or CLI help.
The opt-in `shared-inference` extra pins TorchRL0.15.0 and TensorDict0.15.2;
combine it with `torch-cuda` for shared production inference. CPU component
transport tests do not authorize CPU fallback for that mode.

The separate `godfieldbots-native` uv workspace member uses Maturin1.15.0,
PyO3 0.30.1, rust-numpy0.30.0 and ndarray0.17.2, pinned in its build configuration
and Cargo.lock. ADR0012 adds serde1.0.229/serde_json1.0.151 with arbitrary-precision
numbers; ADR0014 adds bytemuck1.25.2 for safe typed numerical byte views. The root
package retains uv_build and exposes an optional native
extra. Runtime loading is lazy and identifies the actual loaded extension binary,
ABI, build/lock/source digests, parser/resource contracts and fixed recipe. Rust failures never dispatch to
the Python reference backend. ADR0011's target production presets are enabled;
optional diagnostic builds remain isolated from the production extension.

For ADR0011's offline and post-collection paths, Python owns source locks,
authorization, experiment decisions, learning semantics and publication. Rust
returns readonly NumPy-backed buffers plus compact structural evidence through
one data call per chunk. The actual array base owns storage and budget leases
through surviving views. A separate precreated cancellation handle and one
owned FFI executor cover long lifecycle/data operations; cancellation joins work
before releasing locks. Recursive persistent state retires on a prestarted,
budgeted safe-stack Rust thread. Offline owners finalize after fit-child reap;
online batch owners finalize before optimizer dispatch and parent commit. Learning
rewards/GAE/normalization remain Python-owned. Rust supplies ordered index columns
and hashes; Python invokes existing native Arrow/Parquet I/O on typed buffers.
Live participant workers and their information boundary are unchanged.

The current Serde JSON parser contract is `serde-json-v2`; document admission is
`json-document-32x-plus64kib-v1`: estimated32*raw bytes+64KiB before parsing, with
one Arc reservation shared by a journal file's records and retained by source
documents. Ordinary JSON allocations and clones are not individually tracked;
these are soft admission estimates, not RSS quotas. Numeric/NumPy owner capacity
leases still track retained buffers. Coarse metadata-copy counters exclude Serde
heap allocation/copy; OS RSS/PSS is measured separately.

Serde owns JSON grammar/string/number parsing and its default recursion limit.
A narrowly named reserved-member guard rejects escaped
`$serde_json::private::Number` member keys; identical value strings are allowed.
There is no custom depth counter or global postparse depth/digit traversal.
The old native_json_depth field is no longer a current setting; historical
effective_config remains data. Integer range checks remain at actual domain
fields. Scalar Unicode/standard JSON is required; bare NaN/Infinity
and lone surrogates fail early. Python canonical number spelling and metadata
numeric equality remain small compatibility helpers so genuine historical source
hashes and feature bytes stay stable. Cancellation is checked at bounded scans,
file/record and operation boundaries; a parse/sort may finish before cancellation
is observed, and no late result may publish. Safe deep-state retirement remains.

Native sort wrappers name their unstable behavior explicitly. Valid sort keys
are unique, duplicates reject before publication, or tied payloads are
interchangeable membership/lineage values; no current native call requires
stability. Python retains its standard stable sort/sorted. Candidate/journal
sequences are not reordered by these helper sorts. Any future meaningful tie
requires a caller-specific stable sort or explicit tie key.

## Config and compatibility

Standalone supervised HPO6 publishes a bounded latest progress observation
while the training host holds the original parent. The monitor reads that
observation and can inspect hash-checked committed metrics from older runs.
Progress carries aggregate phase and count data and grants no policy, Source
or completion authority.

[ADR0109](adr/0109-native-hpo-campaign-progress.md) publishes Native HPO6 campaign
observations at the campaign directory using the existing progress monitor.
Training and evaluation use the current authorized host's aggregate callbacks.
Host transitions derive committed counts from verified run state and retain the
existing training and evaluation authority.
Terminal progress derives collection rates from the last committed counts and
collection duration. For a running campaign with older telemetry, the watcher
can recover the inference count from one verified update of the active parent.

[ADR0114](adr/0114-rust-player-failure-diagnostics.md) reports bounded exception
and operation context on the existing host stderr. Campaign telemetry retains
the primary failure observation under the existing private writer, outside the
authoritative campaign inventory and the policy input boundary.

[ADR0115](adr/0115-rust-player-collection-failure-evidence.md) captures the writer's
first bounded failure facts and publishes collection failures through the
existing progress owner before teardown. It projects outcome, server-stop and
HTTP custody facts only on failure. Writer custody ACKs, durable commits, and
the recorded eligibility checks retain their existing owners.

[ADR0118](adr/0118-stream-native-retirement-report.md) publishes Native
retirement reports through the existing owned control writer in blocks of up
to 128 games. The parent and Source budgets cover the current encoding block.
The writer computes the report and file digests from the emitted canonical
bytes. The cold audit reads the same record format and checks both digests.

[ADR0071](adr/0071-hpo-tensorboard-watch.md) adds an optional TensorBoard
companion for interactive monitoring of standalone HPO6 parents. The companion
reads a hash-verified prefix of the committed generation chain and appends only
new scalar points. Its temporary event log and loopback HTTP server share the
watcher's lifetime. The native Overview tab uses a single temporary snapshot
from the same observation as terminal rendering. Training keeps ownership of
the run directory and its records.

[ADR0110](adr/0110-hpo-campaign-tensorboard.md) uses the same companion for
Native HPO6 campaigns. The watcher resolves the owned parent from campaign
records, verifies its committed update chain and evaluation receipts, and
keeps separate curves per parent. The current telemetry remains observational.

[ADR0122](adr/0122-hpo-learning-diagnostics.md) adds per-update PPO diagnostics
to the same committed record. The learner derives optimizer and policy
statistics from its existing operands. The Source supplies opponent roles
from the sealed schedule and selected learner endpoints. The companion
projects the optional block onto update, epoch, and opponent scalar tags.

[ADR0123](adr/0123-native-hpo-update-transition-durability.md) groups retirement
of a generation's eligible Native HPO6 checkpoint files under the existing
run owner. The writer synchronizes the shared directories once per barrier and
publishes the existing per-file intents and receipts. Low grouped capacity uses
the per-file path. Native HPO storage observations walk held directories and
count each inode once per fresh observation, including external catalog files.
[Verification](verification/native-hpo-update-transition.md)

[ADR0126](adr/0126-native-hpo-generation-sync-rollback.md) restores the
individual registry, latest and run control writes in Native HPO generation
commit. The parent confirms their writes before publishing the live
generation. It follows the end-to-end comparison of both execution orders.

[ADR0127](adr/0127-native-hpo-cold-audit-pipeline.md) verifies eligible sealed
Native HPO6 updates with a shared read scope. The cold owner maintains the
ordered generation chain, holds the originals and finalizes the audit. A
bounded executor delegates canonical JSON comparison to the pinned Rust
extension within the existing Source budget. The audit receipts retain their
format and original authority.

[ADR0113](adr/0113-model5-v7-default-entry-transition.md) permits the one-time
Model5 v7 preset entry transition. Version 5 selects the evaluation runtime,
concurrency and audit workers from version 4 with the base and output paths
from version 2. The catalog checks the byte-identical version 2 archive and
applies independent pins to both entries after the transition.

[ADR0116](adr/0116-grouped-v7-primary-attack-order.md) prunes v7 primary attack
miracles after an additional attack miracle or Aura using the existing slot
mask traversal. [ADR0117](adr/0117-model5-v7-canonical-fixed-preset.md) makes the
original Model5 W8 HPO path the sole current entry and binds fresh launches of
the convergence settings to the corrected Native build. Git retains the earlier
preset files and their recorded generator and binary bindings.

Use TOML/dataclasses with closed schemas and explicit type/domain checks.
Reject unknown keys, bool-as-int, nonfinite numbers, unknown versions, bad
references/cycles, unsupported models and model/training mismatches before I/O.
Model presets arrive with implementation; do not create fictional working models.

Experiment references actions/model/optional training relative to the originating
file. Merge recursively by field: common training/actions, model and explicit
training differences, experiment overrides, explicitly supplied known CLI fields.
Arrays replace wholesale. Persist effective config, canonical config SHA-256,
input file hashes and resolved paths. Version defaults in the effective config.
Workers receive policy ID/sampling seed and action settings plus an optional safe
checkpoint path/digest binding, never full experiment/server config, raw GameSeed
or diagnostic metadata.

The adopted Simulator permits input for the current nonterminal viewer during
awaiting_action/awaiting_response and, narrowly, resolving with
buy_accept_reject. Its exact existing buy_decision descriptor is required.
Other resolving states remain non-actionable. The buyer comes from current_player,
not active_player; the target's preceding Allow/Mirror response and the buyer's
purchase choice are separate decisions. These public rules follow the new pin;
full-possession Buy behavior is project-provisional under Simulator09 §17.3.

All limits are configurable: initial beam width 64, 512 candidates, 20,000
expansion attempts, sequence length 3; concurrency 2; training sampling seeds 3;
run 2 hours, admission 90 min, execution 119 min, finalization 60s. Smaller smoke
presets bound verification. TestServer presets: join 60s, action 300s, turns 2000,
invalid attempts 3, shutdown 30s, idle 0. Future model settings follow user plan.

## Policy and search

[ADR0098](adr/0098-grouped-card-instance-search.md) adds the explicitly selected
Native grouped generator for standalone Model5 W8 HPO6 on the pinned shared
Simulator. It streams unordered combinations and ordered role transitions from
the acting seat's existing public input. Search budgets apply to visited work
and distinct proposals. The action configuration and Journal bind the actual
generator while the model retains the same public input layout and rule pin.

[ADR0099](adr/0099-grouped-discard-defense-equivalence.md) adds grouped v7 for
the same Native lane. Every policy in a v7 collection uses a five-card limit
for ordinary Discard and a single representative for adjacent interchangeable
passive armor in Defense. The saved action configuration binds the recipe across
collection, source audit and resume.

[ADR0105](adr/0105-grouped-v7-checkpoint-evaluation.md) supports explicitly
scheduled v7 checkpoint panels in the Native HPO6 campaign. The existing Fresh
evaluation workers call the Native v7 candidate generator on the acting seat's
validated public prefix. The campaign retains the existing checkpoint linkage,
paired validation schedule, resource retirement and final-D objective.

[ADR0106](adr/0106-hpo-checkpoint-heuristic-opponent.md) lets Native HPO6 use the
standard or refresh heuristic in its checkpoint and final-D panels. The selected
baseline is fixed for the campaign. The refresh option uses evaluation linkage v3
to record the policy identity and settings.

[ADR0107](adr/0107-hpo-weighted-evaluation-opponents.md) allows multiple configured
heuristic opponents in a Native HPO6 panel. The campaign assigns each seat-swapped
pair once according to those proportions. Linkage v4 binds the requested mix and
the actual schedule across checkpoints and final-D evaluation.

[ADR0111](adr/0111-rust-hpo-batched-evaluation.md) defines the explicit Native
HPO6 batched evaluation route for Model5 W8 with grouped v7. The campaign owns
the original GPU job, frozen-checkpoint reference and evaluator process. The
evaluator owns a shared TestServer and one serving-only CUDA account, and
uses the Rust pair scheduler, the two-seat evaluation Journal and the Model5
batch scorer. Eval8 binds its execution and retirement evidence, and the
campaign independently reopens the saved evaluation. Historical Fresh panels
keep the Eval6 representation. The version 3 convergence preset selects 16
pairs under the same 12 GiB budget, with the wheel and operating evidence
recorded in the [hardware verification](verification/model5-v7-native-batched-evaluation.md).

[ADR0112](adr/0112-rust-eval8-saved-audit.md) adds the opt-in saved Eval8 audit
via `audit_workers`. The original SQLite owner admits one immutable snapshot
per pair. Rust verifies its terminals, journals, candidate columns and
participant Replays within the shared Source allowance, and joins before the
campaign receives the ordered verification facts. The campaign still binds
those facts to the original receipt and storage custody. Version 4 of the
convergence preset selects eight audit workers and 16 evaluation pairs.

[ADR0066](adr/0066-strength-powder-simulator-contract.md) binds the Strength
Powder correction to a new shared Action profile and therefore a new
`rule_signature`. Python and Rust complete an offense containing visible
Strength Powder only when an effective visible card is classified as a weapon.
CostCut binding precedes that check, and the search can extend a powder prefix
with an additional weapon. The Simulator owns actual identity, legality and
Dream draws. Historical shared runs retain their recorded rules.

[ADR0039](adr/0039-refresh-heuristic-and-mixed-opponents.md) accepts the separately
selectable corrected-v2 refresh heuristic and opt-in mixed16 ordinary/HPO training
opponents. [The design](design/heuristic-refresh.md) keeps participant-local
observed-window outcome proxies distinct from causal damage, shared identity
distinct from learned-model metadata, and historical fixed/formal/evaluation
recipes unchanged. Implementation and bounded functional acceptance pass, including
actual ordinary Python/native pause-resume, HPO GPU cap and CLI/Optuna evaluation;
[verification](verification/heuristic-refresh.md) separates failed/historical data
and remaining strength/formal limits. [ADR0040](adr/0040-guardian-acted-public-id-union.md)
repairs corrected GuardianActed public identifier coverage without changing306-ID
encoding or signatures; active native readers require its additive capability.

`DecisionInput` contains a serialized copy of the viewer's validated Observation,
Player-visible Events, history end position, typed metadata, optional same-revision
actor-scoped ActionOptions, and only pinned
catalog definitions whose IDs occur in own hand/learned list. Preserve missing
values and Dream's perceived IDs. Instance IDs are references, never numeric
features. Typed metadata describes syntax, never legal completed actions.
ActionOptions are authorized atomic availability hints. The default search
preset requires them; deliberate observation-only mode is versioned in Config.
Malformed/missing/stale/foreign requested hints stop before selection/Act, with
no automatic fallback. Raw endpoint data is bound to its actor path and checked
against that actor's own visible references; worker validation repeats the check.

`CandidateGenerator.generate(input) -> CandidateSet` is replaceable.
`Policy.reset(...)` and `Policy.select(input, candidates) -> PolicyDecision`
return index, version and optional logprob/value. Each participant uses a fresh
interpreter process with only its own input/history. Generate candidates inside
that process. Do not inherit parent private data or send URLs, replay, diagnostics,
GameSeed or other-player view. Worker termination is bounded by the owner.

ADR0041 adds an explicitly versioned HPO-only exception (scoped implementation
accepted; actual CUDA/Simulator and final acceptance pending):
physical owners remain permanently viewer-partitioned while exclusive episode
leases fully clear private history/RNG/cache/request state at verified handoff.
No physical process receives both seats' views. Parked owners retain real GPU
residency and require live authority through update/Source/commit; only actual
reap releases physical ownership. Ordinary and historical paths remain fresh.

ADR0053 separately permits trusted shared MLP serving under Simulator072dabb
section21.1. Participant CPU processes still receive only their own inputs and
own ordered results; the trusted broker/GPU executor may internally cohost rows.
CPU participants own candidate generation, sampling and Act. Each request binds
execution/game/participant/request/revision/checkpoint; normalization and model
math are local to its row, and expired results cannot produce actions or data.
Shared service residency/cache references are separate from participant slots
and require positive original-child, relay/IPC and broker retirement. Ordinary
PPO retains invocation-local custody; HPO retains its durable GPU gate. The
current implementation/measurement acceptance state is recorded at the top of
this document and in ADR0053; older isolation variants keep their own meanings.

Clean-bootstrap amendment reviewed READY on 2026-10-27: launch a fixed
`python -m gf_simulator_client.worker_bootstrap` with a minimal platform environment,
not multiprocessing's parent-main reimport/pickled factory. Bootstrap imports are
policy-free; scrub argv before importing the configured factory module/qualname.
Pass only policy settings/sampling seed/action settings and viewer input through
length-framed JSON stdin/stdout. Keep policy print output away from protocol;
stderr may be discarded when framed errors remain diagnostic. Never temporarily
mutate parent argv/environment. Validate importable factory references, bound
truncated/malformed frames and import/reset/select failure cleanup, and verify
module-import-time as well as factory/reset absence of sentinel management data.
Filesystem isolation against a hostile policy is outside this information contract.

Separate public space expansion/completion, public pruning, search order and
fixed public heuristic score in `gf_common.actions`. Enumerate and beam share
one space. Preserve order and different instances; deduplicate only exact typed
Action JSON. Hand references cannot repeat; learned miracles use separate public
repeat/payment rules. Finite expansion budget is mandatory even without a length
limit. A currently nonsubmittable prefix can remain extendable. Public pruning
requires cited public rules; uncertain effects are not structural errors.

The initial candidate space is an explicit versioned public subset, not all
engine-legal actions. Turn families: publicly eligible pray, ordered hand/learned
offense, nonweapon discard/sacrifice, publicly identified exchange/sell/buy with
configured resource allocations/targets. Defense: empty response and ordered
hand/learned defense. Buy decision: both boolean choices. Freeze exact supported
and omitted effect-specific cases with generator version/tests. Keep ability
handling explicit, publish omissions,
and measure rejection/empty-set rates. A conservative supported smoke subset is
allowed only with its restrictions recorded. Apply authorized ActionOptions
per action purpose: usable play/response elements, separate trade carriers,
targets and basic flags. A usable-play list is not a discard/sold-item mask.
Never use SequenceOptions, internal support matrices or rejection probes.

Generate children lazily; every attempt, including public-pruned attempts,
consumes budget. Reserve publicly supported basic actions first; insufficient
budget is an error. Basics survive beam/top-K. Track public and approximate
prunes separately. At cutoff return completed candidates only; empty is an
explicit failure, with no synthesized pass/prayer. CandidateSet records ordered
candidates, generator/scorer versions, action-config hash, attempts, public prunes,
approximate drops, latency and cutoff. Models score candidate contents, not index.

## Connection, concurrency and failure ownership

`Environment.run_group(EpisodeGroup) -> GroupResult` owns one repeated-seed
TestServer per group. Same-seed seat swaps share a process; different seeds use
different processes. Precompute game/group order, serialize Create per server,
create games only when needed, pass planned count as `--seed-use-limit`.
Use configurable global concurrency (2), a prebuilt binary, absolute `--config`,
explicit seed, run-owned data/log dirs, idle 0, stdin EOF shutdown. Drain logs
continuously, reap after startup failure/cancel too, escalate to bounded
terminate/kill as needed and record shutdown health. External URLs are never
stopped. Game slots release after replay/journal; server slots after log/reap.

Attestation is sticky and fail-closed: HTTP 200, `no-store`, exact closed schema,
strict types/domains, UUID v4, mode-dependent nullability. Repeated requires
explicit fixed-seed experiment and expected fingerprint. Fingerprint is `v1-`
plus SHA-256(domain `godfield-test-server-seed-fingerprint-v1` + canonical
16-byte seed). Managed CLI seed/startup info/HTTP must match. Verify initially,
before each Create, after Create before Join, on reconnect/recovery and before
resend. Compare all instance/effective fields; any failure/timeout/cancel poisons
the connection and forbids later sends. Here failure means attestation retrieval
or validation failure; an ordinary Join/Act transport failure may attempt the
separately bounded recovery below. These fields stay in run diagnostics.

Never retry Create. Join/Act transport retries: at most 2 after fresh successful
attestation, same command UUID/revision/payload. Rejection/conflict/unknown result
stops the game with diagnostics, no policy re-proposal and no fake win/loss.
Unsupported choices/versions fail explicitly. Use monotonic deadlines for requests,
worker calls and run processing, with separate finalization allowance.

Deadline amendment reviewed READY on 2026-10-27: configurable
`run.report_reserve_seconds` (default 1) and `server.cleanup_reserve_seconds`
(default 2) must be positive and sum to less than finalization allowance.
Work deadline is wall minus report reserve; Replay stops earlier by cleanup
reserve. Hash/schedule/statistics loops check between bounded chunks and all
controllable subprocess/request waits receive remaining time. Report expiry
produces only minimal incomplete diagnostics. Evaluate success after final
persistence; delayed report/manifest writes invalidate return/state, with
best-effort durable correction. Preserve known natural outcomes in failed runs.

Accepted debt: emergency kill/reap/thread join has a bounded grace beyond the
nominal wall (currently worker 0.5s reap + 0.1s thread join, server 1s reap).
Its use or any detected overrun is unsuccessful health and invalidates run,
comparison and data eligibility. Synchronous local atomic persistence and an
unresponsive OS/filesystem cannot provide a hard real-time guarantee; actual
duration and this limitation must be reported. Revisit with an independently
owned writer/report process or external watchdog if normal smoke overruns occur,
nonlocal filesystems are supported, or strict hard-deadline deployment is needed.
This exception does not permit new computation/admission after budget expiry.

Advisor disposition after two deadline repair cycles: zero ordinary grace on
worker abort, linked report hash/success validation for export, and independent
best-effort report/manifest invalidation attempts are required. The invariant is
that the CLI never returns success after detecting overrun, and any durable
failure or inconsistent completion evidence makes export ineligible. If both
invalidation writes fail after successful-looking artifacts were published,
durable state may remain stale. This is accepted filesystem debt, not an
unconditional durable-ineligibility guarantee; treat the failed run directory as
quarantined regardless of stale metadata. Revisit at the OS/I/O triggers above
or when recovery must remain authoritative after dual persistence failure.

Only the event API supplies policy history. Drain pages, keep opaque game/viewer
cursors; ignore events and unbound ActionOptions in Act responses. Fetch hints
through the dedicated actor endpoint paired with the same Observation revision.
Keep Replay as
unaltered diagnostic evidence only. Reconcile actor accepted journal actions and
terminal result against Player Replay. Never alter simulator persistence.
A participant transition spans its decision to its next decision or natural end.
Interrupted runs get no guessed final observation, return or bootstrap.

## Persistence and evaluation

[ADR0035](adr/0035-pack-checksum-read-policy.md) accepts the independently reviewed
design separating normal Pack reading from explicit full storage audits. Normal
admission checks bounded metadata and small controls; each acquired Pack checks
its compressed SHA, bounded expansion and complete member index once. Cached
member references check loan/generation/liveness without I/O. Lightweight original
FD/namespace checks remain at boundaries, and seal-time DB SHA generation remains.
`verify-storage` explicitly checks full databases and all reference expectations;
its PASS grants no Source authority or later-read trust. New custody2 records a
stored expected DB hash under `pack-checksum-v1`, with strict historical custody1
compatibility and an additive native capability. Persisted schemas, original
bytes, learning math and directory default remain unchanged. This supersedes
ADR0034's eager/full-rehash read guarantee. Both final reviews and scoped
acceptance pass:686affected tests, two real pause/resume parents and complete
original/numeric audits. Full evidence and remaining scopes are recorded in
[the policy verification](verification/pack-checksum-read-policy.md).

[ADR0036](adr/0036-packed-decoded-source-retirement.md) adds the independently
reviewed packed Python lifetime split required by actual runtime evidence:
retire consumed decoded records after verified optimizer completion and before
artifact-inspection reservations, using the Source-frozen decision count.
Retain live metadata and physical original custody through the existing complete
prepublication checks/close boundary. Budgets, native/directory behavior and
learning mathematics remain unchanged. Both final reviews and unchanged-budget
fresh-parent acceptance pass. The earlier failed parent is preserved/ineligible;
full-suite evidence before this amendment is explicitly distinguished from the
final affected checks. No qualification or storage-default change is implied.

[ADR0034](adr/0034-sqlite-group-pack.md) accepts the design of an explicit
`sqlite-group-pack-v1` storage foundation: one immutable database per collection,
one zstd3 Pack per managed Simulator group, a Python-only Writer and catalog,
and retained descriptor/DB ArtifactSource custody. The foundation implementation
passes both final reviews and123scoped/legacy checks. Standalone memory/RAM
collection and explicit Config also pass both reviews,616affected/legacy checks
and18real baseline/CPU-CUDA neural games with complete saved-byte audits. Actual
D:9p uses the reviewed terminal-control readonly handoff while Source custody
stays strict. Python original Source/shared-pool/proof2, run4/update4/wire5 and
ordinary PPO now pass both final reviews,610affected checks with actual CUDA,
50postreview file-cap/ownership checks and full static/kernel invariants. Actual
continuous2 and pause1/resume2 MLP CPU-inference/CUDA-learner parents complete
64natural games/4updates; both fresh original/lineage/numeric audits pass.
The earlier update0 budget-failed parent remains immutable/ineligible. Native3B
logical provider/plan4/Original16/RAW also passes both final reviews after
constructor/admission/gen0 fixes, all3model fixture parity and actual CPU/CUDA-
inference continuous2/pause1-resume2 with CUDA learner (64natural/4updates).
Both fresh original/numeric/lineage audits pass; source-matched release/MIMALLOC
wheel904038e1 passed that milestone; final integrated releaseELFda042804 is now
installed with both earlier binaries/metadata retained. Identical-byte HDD archival
comparison completes six pairs and reports faster writes/smaller archives but
slower verified reads; directory default stays.
An actual D: startup failure also exposed lineage control rename visibility while
an original FD stays open. The reviewed owned writer-close/namespace/readonly
handoff now passes both reviews,372scoped regressions and12actual D:/ext4 control
probes for old/new Configs and both publication modes. It preserves canonical
bytes, scanner tuple shapes and ordinary Source identity checks.
The formal storage-only variant, final64 same-parent/provider lifetime,
Dataset4 and packed Tree provenance/transport now pass independent correctness
and conformance re-reviews. Candidate2's1469affected HOST checks and157Rust
checks pass; the unadmitted64episode directory/packed comparison preserves all
own DTO/token/numeric banks. Controlled fixture fitting remains unqualified.
Formal/Tree terminal probes pass30cases;6compound D:namespace faults cannot be
constructed on the current9p mount and remain explicitly unexercised with
uncertain cleanup retained. Parent/control/pruning workflows on that mount are
not claimed supported; normal packed DB placement on D: uses ext4 parent data.
Genuine formal/final64/qualified Dataset4 fitting remains NOT RUN.
The revised ext4PPO+HDDcollector four-trial comparison also completes, with
two updates/pause-resume and actual collector overlap in every trial. All four
ordinary complete-parent original/numeric/retention audits preserve byte/stat
identity; independent arithmetic/condition audits pass. Final whole-project
acceptance records the remaining verification scopes in the ledger; this is not
training-quality acceptance.
The default directory storage,
old Config identities and logical Collection5/Journal6/codec2 remain unchanged.
The [design](design/sqlite-group-pack-v1.md) fixes the physical contract,
seal/Writer retirement/publication ordering and managed memory-budget limits;
the [ledger](design/sqlite-group-pack-progress.md) records current scope.

Versioned participant JSONL journals retain exact input/history boundary,
ordered CandidateSet, selection, policy version/logprob/value, command identity,
acknowledgement and timing. Commit acceptance only on positive response or verified
idempotent recovery; interrupted requests remain pending. The run manifest keeps
management separate: revisions/dirty states, binary/config/input hashes,
schema/catalog/reward versions, seeds, policies and conditions. Finalize atomically,
retain incomplete runs, and report save failures separately from known outcome.

Persisted-provenance and ADR0003/0005 reviewed READY on 2026-10-27: journal schema 4
headers carry unique run ID, actual Game ID, episode ID and viewer. Manifest maps
these to schedule/pair/seed/ancestry/split and records independent health/replay
reconciliation. Export requires the finalized linked manifest (source journal's
grandparent `manifest.json`), validates identities and all semantic versions,
and rejects detached/running/conflicting sources or duplicate participant identity.
Derived schema 4 rows add run/Game IDs and split. Sidecar preserves source and
manifest hashes, individual config/code/model provenance, group identities and
declared splits. Across runs, union equal seed/common ancestry and reject split
conflicts; do not reassign. GameSeed and management fields remain sidecar-only.
Different compatible model/config identities may coexist with individual provenance.
Retain end/result metadata for zero-decision/interrupted episodes in the sidecar.
Eligibility checks pending acknowledgements, episode/group health, failures and
Replay reconciliation, rather than trusting run status alone. Known natural
outcomes remain intact even for ineligible runs. Schema 1/2/3 historical artifacts
are retained and explicitly rejected, not reinterpreted as schema 4.
Run manifest schema 3, feature `participant-json-v2`, generator
`public-atomic-subset-v3`, hint mode and `policy_input_version` identify this
authorized input boundary. Journal input stores the delivered hint snapshot;
reader/export verify owner/revision/references/presence against header mode and
linked config. No historical availability is inferred or regenerated.
Generator v3 adds only hinted own-hand `atkBy2xMP` weapon singletons, outside
multi-element prefix search, with existing target/budget guards. Its scorer
remains approximate for absent printed attack values. Historical generator-v2
sources are explicitly unsupported by current readers; formats do not change.
Reviewed normative document SHA-256 values identify the user's changed contract
even when Simulator HEAD is unchanged. Optional local source provenance records
actual document hashes and dirty state; standalone wheels retain the reviewed
declaration without requiring a checkout or claiming verified binary provenance.
`end_projection_version=simulator-closure-v1` is pinned in run, journal header
and derived provenance. A diagnostic `simulator_abort_reason` is recorded only
after matching complete validated closure identities from both reconciled Player
Replays. Exact `turn_limit_exceeded` becomes nonterminal `truncated`; other abort
causes remain `aborted`. Raw acknowledgements/Replays and local failures remain
intact, and known natural results are never overridden. No synthetic terminal
transition, reward, final observation or bootstrap is created. Reasons stay in
end/result diagnostics and sidecars, not policy inputs/feature rows or Parquet
schema metadata. See ADR0003 for compatibility and evidence requirements.

Optional deterministic Parquet conversion rejects incompatible/mixed versions,
preserves candidate order and original input, records source hashes and derived
schema/feature/reward versions. Both views, same-seed repeats and common fork
ancestry belong to the same split. Natural terminal reward: win +1, loss -1,
draw 0; intermediate 0. Interruptions/rejections receive no terminal labels.

Evaluation predefines seed/seat-swap pairs shared by all model comparisons.
Report W/D/L with explicit natural-end denominators, completion, truncations,
aborts, unsupported contracts, rejections, transport/infrastructure/save/process
failures separately. Seed-cluster bootstrap 95% intervals cluster both seats and
repeated seeds. Incomplete pairs cannot count as successful comparisons. Include
first-seat/opponent breakdown and measured search/candidate counts, latency
p50/p95, throughput, wall time, memory/artifact size (null when unmeasured).
Final test size is fixed from validation only: pilot 64 pairs, half-width .05,
bounds 256–2048; never select from test outcomes.

CLI: `smoke`, `collect`, `evaluate`, `benchmark`, config validation, journal
export and Phase 4 `train`. Learning feasibility is separate:
fixed-policy pilot 64 games × 3 sampling seeds, all natural and within budget.
Failure leaves the gate unfulfilled and stops dependent learning experiments;
never retain only successful episodes or manufacture bootstrap labels.

## LightGBM training and inference

`gf_models.config` and `gf_models.encoder` own model-neutral closed settings and
the pure participant/candidate encoder; legacy LightGBM paths re-export them.
`gf_models.lightgbm` owns its model-specific settings, native CPU fit/predict and
inference artifact schema 2. The encoder `participant-action-v1`
supports current observation and bounded public-event aggregates. Own visible
definitions, ordered hand/learned references, missingness and same-revision atomic
hints are encoded; candidate position, numeric instance IDs and management
metadata are excluded. Each candidate is independently scored. Oversized
sequences fail validation instead of being silently truncated.

`gf_training.q_data` shares the journal exporter's validated schema-4 projection.
It accepts whole finalized healthy natural runs, creates one final-return target
only for each positively acknowledged selected action, and validates train,
validation and pilot seed/ancestry unions together. Feasibility recomputes the
pilot's fixed 64-game × three-policy-seed schedule and original budget; a sidecar
eligibility flag alone cannot authorize fit. Decision target/overshoot and all
source rows are checked before the native process starts. The failed current
pilot remains ineligible; no production fit or model-quality claim is made.

CLI selects model/training presets with the existing merge rules. It composes
safe runtime bindings; exact inference-manifest hashes distinguish checkpoints
of the same model, including swapped seats. Parent preflight validates only
metadata, hashes and the linked completed training run. Native loading occurs
in an owned clean participant interpreter before any Simulator listener starts.
Workers recheck the pinned artifact and use the shared encoder. Baseline help,
config loading and imports require no ML library.

Each fresh training seed has its own original configured budget. Recorded source
collection time is deduplicated and charged with current ingestion, encoding,
provenance hashing, fit, saving and cleanup. Shared feasibility validation is
identified separately. Current-fit Git/package/module provenance is distinct
from source-run provenance. Request and numeric-input digests are checked by the
native child. The child receives numeric arrays and closed model parameters;
source control metadata stays in the parent training record. Native model RNG
parameters in LightGBM text are allowed; Simulator GameSeed and source paths are
not native parameters or features.

The native fit subprocess self-validates an unready staging model. Parent drains
bounded logs and reaps it before persisting completed `training.json`, then
publishes checkpoint readiness last. Failure, cancellation, cleanup issues and
detected overruns independently invalidate run and checkpoint. Formal inference
requires both the ready/hash-compatible checkpoint and its healthy completed
training record; either durable failure blocks use. Persisted cost fields are
explicit pre-write snapshots; returned completion cost includes final writes and
corrections. Concurrent/repeated worker close and cancellation join the same
owned cleanup task without resetting its first deadline, preserving the original
operation error until process, thread and streams have been reclaimed.

Artifacts contain native `model.txt` and closed inference JSON, without pickles.
Schema 2 requires simulator_contract_revision equal to the supported pin; old
schema-1 artifacts and wrong/missing identities are explicitly unsupported before
native loading, including toy loads. Inclusive-generation training completion
stays schema 1; fixed-data training uses schema 2 as described below.
Model, encoder, runtime, catalog, input/reward/projection and candidate-generation
identities must match. `purpose=toy` permits explicit synthetic component tests
only; formal commands reject it before startup. LightGBM training is fresh only;
its resume is rejected before work. Existing OS/filesystem blocking and dual-write
failure debt remains explicit; portable inference export and broader native
runtime compatibility are deferred to Phase 9. LightGBM adds no runtime dependency.

## MLP PPO, generations and fixed datasets

Native HPO6 can declare a version 2 training-opponent curriculum. Its outer
update schedule pins each game's opponent, checkpoint source update and
learning viewers. The Rust actor records the two participant projections.
The sealed Source selects both trajectories for self play and only the current
policy seat for other opponents. An immutable checkpoint can back multiple
logical roles. The selected viewer and source update remain part of every
training and replay audit. Checkpoint-specific queues share the existing Torch
serving recipes and participant-local RNG/sequence rules. Live validation
parks the trainer and lends an isolated evaluator access to frozen weights
under the original supervisor. [Design and verification status](adr/0121-hpo6-training-opponents-and-live-validation.md)

[ADR0008](adr/0008-mlp-ppo-generations-and-fixed-data.md) pins the complete v1
recipe. `gf_models.mlp` owns CPU categorical inference and public inference
artifacts. Actor uses the common public-aggregate encoder with CPU signed log1p
and FP32 conversion; critic excludes candidate features by explicit name prefix.
Both have two 128-wide ReLU layers with CPU orthogonal initialization. Config
dispatch rejects cross-model settings before I/O. Inference device is CPU;
learning device is explicitly `cuda:0` or the separate CPU preset.

`gf_training.ppo` owns GAE/rollout projection; `ppo_numeric` owns deterministic
IEEE FP32 Torch/Adam update math. A single clean `ppo_worker` child owns numerical state and GPU for each
invocation. The coordinator never imports Torch. Numeric IPC carries closed
requests and hashed typed NumPy shards bounded to 64 MiB. Whole-batch frozen
CPU/saved/device parity precedes any Adam mutation. Logical minibatches have
128 decisions and accumulate padded microbatches of at most 4096 candidate
slots, clipping/stepping once per logical minibatch. CUDA synchronization
precedes finite metric checks, CPU-array persistence and acknowledgement.
Unavailable devices, mismatch, OOM or asynchronous errors fail without fallback.

`gf_training.collection` defines the injected `CollectionPlan` and
`FinalizedCollection` values. CLI composes the existing environment, journals,
Replay checks and finalizer; training has no CLI/HTTP dependency. Each admitted
batch fixes eight train-namespace seed pairs, swapping learner seats explicitly:
two Random, two heuristic and four uniformly selected periodic snapshot pairs.
CPU inference processes retain only participant-visible inputs. Learner role
never comes from comparing policy IDs; generation-zero self-play is unambiguous.
New collection manifest schema 4 links parent/run/batch/generation and learner
seats. Schema 3 has an explicit legacy serializer without learner metadata and
retains the existing 192-game pilot proof. Journal/derived schema 4 is unchanged.

`gf_training.lineage` owns run flock, immutable generation/update records,
separate latest/state and deletion receipts. Generation zero, every tenth and
latest inference/resume arrays remain; all inference manifests and generation
hashes remain even after nonperiodic array deletion. Checkpoints use closed
JSON and preallocation-validated typed NumPy arrays, never pickle. Resume
includes Adam, CPU/CUDA/shuffle and schedule/opponent RNG, counters and pool.
The lifetime lock protects validation, commit and retention. General formal
MLP bindings require a complete healthy parent's final generation; owned PPO
collection constructs separate safe bindings to committed current/pool policies.

`ppo_run` applies original absolute 7200/5400/7140-second wall/admission/execution
deadlines, 1000 updates, 10 GiB soft storage and 1 GiB admission reservation.
Already-admitted queued groups use execution cutoff. Any batch/update/save/
cleanup failure invalidates the whole parent. At pre-batch limits, at least one
update and healthy drained work permit completion. Explicit absolute
`--pause-after-update` stops only at a committed boundary, after child reap.
Only paused runs resume, with unchanged recorded code bytes/runtime/config/
device/hardware identities and original deadlines; clock rollback and concurrent
ownership are rejected. Parent identity freezes actual Simulator binary and
server-TOML bytes plus configured source/spec snapshots. Each collection is
checked against that identity, including final-policy validation. The CUDA
learner records supported driver API version; this is not an exact NVIDIA
driver-build identity. Cross-build determinism remains unverified.
Capacity is a measured soft limit; existing OS/filesystem debt still applies.

`fixed_data` revalidates all original journal/Replay/report/parent/chain evidence,
requires ordered complete parents at seeds 17/29/43, selects every learner train
action and only the final-policy learner validation view, and freezes source
hashes/counts/generation ranges/splits/costs in a dataset manifest. Final-policy
validation uses the existing 32 seed pairs, half Random and half heuristic,
64 games per parent. Failed parents invalidate every earlier batch for offline
use. Shared projection and source ingestion default to complete-parent
qualification; only an exact live-lock `OnlinePPOContext` authorizes the running
coordinator's current frozen batch. Legacy inclusive LightGBM accepts schema 3
sources only. `dataset build`, `inspect` and regenerable Parquet `index` use the manifest
as authority; indexes/eligibility flags never authorize fit independently.
LightGBM labels are accepted actions and natural final returns, never PPO values.

Fixed-data LightGBM records schema 2 and includes original-source revalidation,
encoding, fit, save and cleanup within each 7200s fit budget. Shared generation
cost has one dataset identity and is reported separately from fit charges; it
is deduplicated across recipes/seeds. Legacy inclusive-generation schema 1 and
its pilot/decision-budget requirements remain. No equal-total-cost PPO claim
or final-test result follows from this comparison.

Inference timing is measured around policy.select inside the worker after search,
then sent as diagnostic metadata and reported separately from whole-worker
journal selection timing. It never enters PolicyDecision, features or journal
schema. CPU/GPU memory and elapsed metrics state their measured scope.

### CUDA collection with the Rust player runtime

[ADR0059](adr/0059-rust-player-cuda-batch-inference.md) records the
`batched-torch-v1` recipe for Model3 and schema 6 Model4 collection.
The Rust scheduler still forms batches and commits accepted responses and
participant RNG. Python scores matching immutable checkpoints and fixed
candidate and event shapes under the existing Torch lock. Request geometry
depends on its own candidate and event lengths and the configured Rust cap.
CPU sampling consumes only the request's ordered valid results.

Collection admission fixes each shape after checkpoint publication. It uses
observed same-host learner and cache storage, the model and binding limits,
and modeled live group allocations. The default per-tensor allowance for
temporary CUDA batch inference allocations is 128 MiB. Model declarations
below 64 MiB retain their lower allowance. Learning and saved arrays use
their existing 64 MiB ceiling. A shape that exceeds its admission uses
scalar serving. Failed CUDA operations retain their owners through producer
retirement and the device fence. Omitted configuration and CPU serving use
scalar inference. Resume binds the exact effective recipe and producer.

The explicit `batched-torch-graph-v1` recipe uses the measured minimum
candidate and positive-event buckets of 64 and 16. It captures one
`(32, 64, 16)` forward for the current immutable learner checkpoint when
the compute profile, runtime and memory allowance support it. Eager
serving handles the other admitted shapes. The collection owns the Graph
until native producers settle and the device is fenced. Its static banks
and private allocator pool are charged separately from checkpoint weights.
Fresh Tokio declarations default to 16 workers. Effective configuration
stores the worker count, and explicit worker values remain valid.
The [verification record](verification/rust-player-cuda-batch-inference.md)
tracks functional and performance acceptance.

HPO6 `batched-torch-sequence-v1` uses the same Rust actor and FIFO for
Model4 GRU and Transformer. Rust reports ordered row acceptance and retains
the game slot through the service's retirement acknowledgement. The
single PyTorch service stages hidden state or the next KV slot and advances
the committed sequence only after a positive row result. It groups fixed
geometry by checkpoint and own input lengths. Transformer groups also
share the rows' committed own history length. The capacity planner funds
up to the overlapping scheduled sequence seats and admits group scratch
within the same device account. Failed retirement halts admission while
the existing scheduler, writer and device owners settle.

Model5 parallel-window CUDA can [hand off a full batch ahead of the scorer](adr/0091-full-batch-inference-prefetch.md).
A dedicated host exporter moves one work item from the same Rust FIFO while
the scorer works. The scorer alone commits results, advances history, and
acknowledges retirement. Partial batches retain the existing formation deadline
when the scorer is waiting. The exporter joins before the existing device fence.

[ADR0092](adr/0092-model5-cuda-input-lookahead.md) extends that handoff to the
first compatible W8 CUDA group using two bounded pinned and device input banks.
Copy completion precedes the group's reads on the scorer stream. With capacity
for both provisional histories, a ready next batch from disjoint games can score
while a CPU worker returns the previous answer. The scorer still applies Native
acceptance, releases routes, and acknowledges retirements in order.

Native HPO6 v2 W8 training at CUDA batch width 32 packs unstaged Eager groups
into the smallest power-of-two input bank that holds all their useful rows,
with a minimum of two. Staged groups retain their original input banks and
copy events. The existing forward already slices to the useful rows, and the
original batch admission, reservations and acceptance orders continue to apply.
Optional collection diagnostics account for the actual packed widths.
[Verification](verification/hpo-w8-optimization-adoption-followup.md)

Sequence HPO6 uses `canonical-python` Numeric6 from the sealed Journal6 and
the existing sequence PPO learner. The run saves at update boundaries and
new collection games start with empty sequence caches. The effective
configuration and producer fingerprints bind the explicit recipe on resume.
The MLP and Model3 inference recipes continue to use their existing dispatch
and Source paths. [Sequence design](design/rust-player-sequence-hpo.md)

## Verification and acceptance

Unit/HTTP fixture tests cover strict config precedence/path origins/hashes;
sticky attestation including cancellation; retry identities; participant input
serialization; finite lazy search budgets/order/basics/prefixes/enum-beam agreement;
journal roundtrip/export/split/compatibility; outcome-health separation and
seed-cluster statistics. Opt-in real-binary integration covers repeated-create
independence, baseline natural termination, replay reconciliation and cleanup.

[ADR0025](adr/0025-session-shared-pytest-ppo-sources.md) accepts the design for
lazy session-generated legacy synthetic PPO test sources, with a private
regular-file copy for every `frozen_sources` consumer. The untouched template
must pass full original-source validation before any relocation/resealing;
finished clones pass the same production readers with independent paths/locks.
All three learning seeds and original numerical generation remain. This is
pytest-only ownership, with no cross-run cache, production migration API or
new learning authority. Both final reviews are READY; the whole suite passes
3978tests/247skips and the same48-pass/8-skip selection falls from219.08to72.22s.
One session generation and24private fixture requests pass the final trace and
original-data revalidation. Root accepts this test-only increment; full Ruff's
four pre-existing untracked-user-script findings remain outside its changes.

[ADR0026](adr/0026-structured-ppo-test-reference-reuse.md) separately accepts the
design for reusing one completed default CPU MLP reference execution across
structured PPO assertions. A fresh pause/resume parent uses the actual canonical
configuration, while recorded reference evidence remains read-only and fully
reaped. GRU/Transformer/CUDA default paths retain fresh references, and all
original scenarios/budgets/assertions remain. Both final reviews retain READY
after the raw-source comparison correction;42module tests pass, including all35
originals, and measured wall falls546.87to455.41s. Related/selective219passes/
6unchanged CUDA skips and full4232collection pass. Root accepts this bounded
test-only change; no new whole-suite runtime or actual CUDA execution is claimed.

[ADR0027](adr/0027-pytest-cpu-participant-pool.md) accepts the design for an
explicit pytest-only CPU collection pool. Normal collection/CUDA/native helpers
and the cold MLP reference stay fresh. The test exception partitions real owners
by viewer, uses versioned episode epochs/original bootstrap semantics, revalidates
and resets cached policies, and keeps physical reservations until actual reap.
A private guarded prepublication finalizer records diagnostic lifecycle evidence;
no policy inputs, Journal schema or Source authority is expanded. Both final
reviews are READY after stale-loan/error-precedence/deadline fixes. Original42
cases pass and measured wall falls455.89to241.87s. The4280-case whole run has
4032passes/247skips/one NEW test-expectation failure; a precise test-only correction
and48pool-case rerun pass with implementation hashes unchanged. Root accepts
that documented full-plus-delta evidence, not a new fully green whole invocation.
Source-matched157module wheel and optional-free normal-worker checks also pass.

[ADR0028](adr/0028-pytest-parallel-participant-readiness.md) additionally accepts
explicit same-game concurrent readiness in ordinary CPU pytest collection.
The test-owned helper retains/drains both original initializers using one
shielded gather, closes unscheduled coroutines and preserves concrete errors
under repeated cancellation. Default/CUDA/source routes retain serial readiness;
the cold MLP reference retains fresh physical processes. Both final reviews are
READY; original42cases PASS with measured241.87to231.79s (4.17%), plus279related
passes/6unchangedCUDA skips, Ruff/mypy157 and full4301collection. Actual retained
before/after MLP/GRU initial/final916arrays and384decision projections match.
Application/native/config bytes, process lifetimes and collection-before-update
real reap stay unchanged. No new whole-suite timing or green-run claim is made.

[ADR0029](adr/0029-lazy-cpu-deterministic-runtime.md) accepts CPU-only compiler
initialization deferral in the shared pinned Torch runtime. Environment-first
late defaults, ordinary import-lock joining and public debug-error mode preserve
core/backend policy and the caller-context compiler override; CUDA keeps its
original setter. NUMERICS/formats stay unchanged with actual2112G0/G2arrays and
768decision-content comparisons across all3models. Changed producer/policy IDs
remain correctly pinned. Both reviews are READY; same42cases PASS231.79to195.84s
(15.51%). Full4305cases PASS4058/247skips/zero failures, wall1177.96s; separate
actualCUDA6/mixed-device, Ruff/mypy157, source-matched wheel and optional-free
baseline checks pass. Compiled kernels, CPU-only distribution and unrelated new
context defaults remain explicit limitations, revisited at a new threaded/compiled
consumer or Torch upgrade. Process lifetimes and simulator contracts stay fixed.

[ADR0030](adr/0030-pytest-preloaded-cpu-launch.md) accepts explicit Linux CPU
preloaded launch for pytest. A clean-exec single-thread Torch-only template owns
direct fork/wait; original actor/pool bootstraps retain model/private state.
Pending creation is guarded before external sends; only real PID/wait receipts
release actor leases after I/O retirement. Lost status quarantines parents and
retains reservations even after WNOWAIT-protected group containment. Default/
CUDA/native/source paths stay unchanged. The MLP reference is explicitly fresh-
forked with independent normal cold coverage retained. Both reviews are READY;
same42cases PASS195.84→161.16s and2112arrays/768decisions remain exact. Full4359
cases PASS4112/247skips, wall1205.43s;54new safety tests make the default suite
27.47s slower than the prior run, an explicit coverage cost. Related333/6skips,
actualCUDA6, Ruff/mypy157 and wheel/optional-free baseline checks pass. No new
data/numerical recipe or Source authority is introduced. OS/pinned-backend and
soft auxiliary-memory limits remain explicit in verification.
Following the owner's subsequent request, 38 real-process/heavy launcher checks
now require `GFB_RUN_CPU_PRELOAD_SAFETY=1`; the 16 inexpensive checks remain in
default pytest. This changes test selection only. The CPU PPO launch optimization
remains enabled, and all assertions and workloads are retained for explicit runs.
The full-run counts and timings above precede this selection change.

[ADR0031](adr/0031-tree-pytest-preloaded-cpu-launch.md) extends the reviewed
design to Tree Dataset pytest preparation: one module-scoped Torch-only template,
fresh episode actors, and exact actor-only final-validation admission with
prepublication health/retirement and original-context rechecks. Independent
design and final correctness/conformance reviews are READY; implementation and
acceptance are complete. Matched target pytest time falls200.56 ->80.97s, with
876arrays/1,024decisions/512Tree features and labels exact against cold originals.
Full4,396cases PASS4,111/285skips, external1,026.74s;37new lightweight tests are
included, while the38heavy safety tests retain explicit opt-in. Related378/6skips,
Ruff/mypy157 and wheel/optional-free startup checks pass.
The original three cold preflight actors, dataset/source checks and workloads
remain required. No validation participant pool or public runtime default changes.

[ADR0032](adr/0032-native-pytest-preloaded-actors.md) extends the private fresh-actor
preload path to the native structured Source tests, with complete loaded-envelope/
sealed-input checks and the SAME live learner/ledger retained through publication.
[ADR0033](adr/0033-pytest-preloaded-numerical-children.md) adds a separate one-ticket
numeric template for explicitly selected CPU wire/Source cases. Canonical process
adoption/creation settlement and strict default visibility remain application-owned;
the test adapter owns async pipes, real broker statuses and retained retirement.
Both designs and final independent code reviews are READY after concrete deadline/
admission/terminal-cleanup fixes. Final integrated verification and acceptance are
complete:4,177PASS/327skips/zero failures across4,504cases, external942.93s with
358code/config hashes frozen. The matched51-case probe falls194.02 ->107.57s;
native and numerical saved arrays/raw decisions/source states match actual cold
originals under independently validated producer identities. Related300/CUDA7,
Ruff/mypy157, exact source wheel and optional-free normal startup pass. New66light
passes and42explicit heavy skips are added; prior4,396statuses are preserved.
Numerical/Source algorithms and protocols remain original; cold, CUDA, legacy
and unsupported-runtime defaults are separate. New expensive faults are opt-in.

[ADR0058](adr/0058-four-pytest-workers.md) sets four file-scheduled pytest
workers through the development-only xdist plugin. Each worker owns its
session fixtures. Serial GPU and timing checks select `-n 0`. The verified
default CPU run passed 8,942 cases with the recorded archive exclusions.

Checks: `uv run pytest`, `uv run ruff check .`, `uv run mypy src`; wheel installed
in a separate Python 3.14 environment, baseline without ML imports. Verify CPU
compatibility per implemented extra. Record exact commands and PASS/FAIL/NOT RUN
in `docs/verification/`, with phase gates and measured limitations.
Independent correctness and architecture conformance reviews precede acceptance.
Root owns docs/project presets/acceptance; one implementer owns Python/tests;
other agents are read-only. No agent edits the simulator. Root owns the user's
authorized local commits; publishing remains separately authorized work.
