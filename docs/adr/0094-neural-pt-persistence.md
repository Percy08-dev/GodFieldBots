# 0094: Neural PT persistence and Native collection publication

- Status: Accepted and adopted
- Date: 2026-12-01
- Decision owner: root
- Review: Design and implementation reviewed for architecture conformance and correctness
- Implementation: `7457270`

## Context

Neural checkpoints and PPO numerical inputs are currently split across NPZ
files and JSON sidecars. Some generation transitions also re-read the payload
multiple times. Native Journal collection builds a Pack, then decodes its own
output for insertion. Staged publication verifies the entire database and its
Packs before each handoff. The [serial baseline](/mnt/gf_data/model5-collection-serial-audit-20261130-dH7bMP/serial.json)
measures these costs on the shared TestServer path.

## Decision

### Neural files and validation

`gf_models` owns a lazy Torch codec shared by inference, training and audits.
Each payload uses Torch's ZIP serialization and the restricted loader
`torch.load(..., weights_only=True, map_location="cpu")`. JSON controls bind a
versioned format, canonical basename, stored bytes, tensor storage bytes and
expected SHA-256. They retain the small model, action, generation, parent and
Source controls used for admission. Per-array shape, offset, type, and RNG or
optimizer contents live in PT. Existing model and Source semantic revisions
remain meaningful. Every neural entry requires the new storage discriminator
and reports unsupported persistence for old artifacts. Reproducing an earlier
run requires its original Git revision and runtime. LightGBM retains `model.txt`.
Tree and standalone LightGBM matrix codecs remain owned by those backends.

- `weights.pt` contains CPU tensors keyed by `state_dict` names. Its loader
  checks exact names, dtypes and shapes against the actual model schema and
  checks tensor values at the numerical boundary. Continuous serving receives
  the original immutable RAM snapshot, bound to the completed save receipt.
  Existing memfd transport remains available for a separate resident actor.
  Legacy subprocess learning and non-owned shared serving use the same PT
  byte stream in an invocation-owned tmpfs file. A writer-produced receipt
  binds the RAM file's inode and size to its durable run checkpoint. The child
  receives the invocation owner and run root through its scrubbed launch
  environment. The committed inference manifest selects the snapshot. Keep
  the active generation and its retained opponent pool. Retire snapshots only
  after their participants or serving loans have reaped. Cold acquisition can
  seed the pool from the admitted durable checkpoint once. Evaluation and
  standalone inference use the durable reader.
- `resume.pt` contains the raw Adam `state_dict`, step count, CPU/CUDA Torch
  RNG and shuffle RNG. Use the actual network/optimizer parameter identity and
  store the corresponding ordered parameter names alongside it. Validate the
  names against `named_parameters()` and require the serialized group IDs in
  the same canonical order as the fresh owned optimizer. Bind the resume
  control to the matching inference digest. Check group options, order, moment
  keys/dtypes/shapes, step bounds and RNG types/count before restoring the
  optimizer with its native API. Allow empty initial state and the existing
  supported per-parameter step counts. CPU snapshot and PT use the same
  captured state. The owned learner's successful fresh save transfers only
  the immutable inference backing and the full save receipt. Adam and RNG
  remain with the live learner. Cold restore alone transfers the acquired
  `resume.pt` bytes through a one-use sealed bank bound to the restore request,
  matching inference and original backing. The child decodes it once and
  retires the bank after the restore acknowledgement. This replaces ADR0043's
  permanent dual-bank learner transfer. The actor protocol stays inference-only.
  Preserve the separately validated training recipe and runtime identity.
- `rollout.pt` groups arrays by `(dtype, ndim)` into flat, contiguous one-
  dimensional CPU tensors. Each group owns names, shapes and element offsets.
  Preserve the existing episode/frame traversal and selected-row ordering.
  Store numerical or per-row reconstruction metadata in PT when it would
  otherwise duplicate the array tables. Readers check unique names, valid shapes,
  canonical complete spans and model/Source correspondence, then use tensor
  views as needed by each learner. Legacy MLP and sequence PPO use the same
  container. Existing Nature/Replay/Journal acceptance and fixed-data labels
  retain their owners and semantics.

Save through an append-only SHA-256 stream to an exclusive temporary file.
Synchronize it and atomically install the completed file before publishing its
control. Exceptions leave no complete payload/control receipt. Reuse the save
digest and stat identity with the live producer, and use the existing generation
commit for visibility. If save returns across a process boundary, the caller
adopts the exact worker completion and checks filenames, identities and sizes.
Normal acquisitions validate controls, file size and identity and load from
the same open file. `--verify-hashes` defaults off at training, resume,
evaluation and verification entrances. An enabled acquisition compares the
SHA once on that descriptor before decoding. Inspect-only file inventory
checks do not acquire tensors. Operation control explicitly carries the choice
to child processes. Records distinguish expected digests, verified reads and
omitted checks. Rechecks use stat identity for the lifetime of the owner.
Check expected payload filenames, sizes and digests in the closed inventory
and compare resume/inference/Source control references regardless of the hash
mode. With verification disabled, a same-size replacement that also passes
structure and binding checks can only be detected while a prior inode owner
still holds the original. A new acquisition needs hash verification to detect it.

The legacy coordinator and lineage/control-only scanners stay metadata-only.
Their existing numerical subprocesses decode or restore PT where they consume
the tensors. A coordinator that owns NumPy rollout operands imports CPU Torch
lazily in its numerical writer phase so it can save the existing arrays in
place. The existing HPO/Native cold import owner also decodes PT when it
produces its RAM handoff, with one lazy CPU Torch import and no device/runtime
configuration. Charge the cold process's measured Torch import footprint
separately from temporary file/tensor buffers. Full numerical audits use the
same CPU codec in their numerical owner. Both opening and decoding use one
retained descriptor when performed together. Read-only registration/reference
checks never materialize a payload simply to confirm a commit.

Charge actual tensor storage once per owner and model the overlap of old CPU
state, the immutable snapshot, grouped rollout slabs, indexing metadata, live
views and any required copies before allocation. For load admission bound
uncompressed ZIP metadata and pickle bytes separately from the declared tensor
storage, then check the loaded payload against actual storage and shape needs.
The envelope models known producer artifacts and ordinary corruption. It does
not guarantee a hard allocation quota for hostile tensor reconstruction.
Avoid the former shard
multiplier and avoid eagerly constructing a tensor per saved rollout row.

### Native collection

1. The shared TestServer process owner verifies the executed receipt once. A
   single writer command receives the complete immutable plans and contexts
   with that common evidence. Cache invariant classification/policy inputs and
   header templates for the command. Validate every run, episode, trial, seat,
   seed, checkpoint and deadline against the matching plan and runtime spec.
   Install the registry as a batch, then allow the scheduler to create games.
   A failed batch remains private. Native admission stays closed until all
   registrations succeed. Keep the existing cohort path for independent servers.
2. Extend the existing Rust `RolloutPack` owner with the member facts it has
   at compression. The in-process writer receives one owner, with a compressed
   buffer and index, stored size, uncompressed size and digest. Generic bytes
   input keeps decode-and-verify admission. Both paths use the same SQLite
   transaction for names, idempotent replay, episode/reference consistency
   and insertion. Caller-supplied bytes and metadata cannot take the trusted
   producer path. Maintain GroupPack 1 and the current SQLite schema.
3. The sealed database's original descriptor supplies the expected digest.
   Hold both source and destination FDs across bounded copy, size/inode checks,
   synchronization, installation and catalog transaction. Keep validation of
   sealed index and control identity and verify original owners on handoff.
   Publication retains failed or uncertain state under existing quarantine
   rules and grants a Source only after confirmed sync and catalog success.
   Normal publication trusts the closed writer and the pinned copy, with no
   second full-file hash or Pack audit. `verify-storage` independently scans
   the database and all Packs. `--full-source-audit` runs semantic comparison
   of Journal, Replay and numerical PPO inputs through their established owners.
   Native PPO records `sealed-pack-custody-v2` to identify the producer's
   expected database digest. A requested read-side hash verifies its content
   separately. Physical and semantic audit results state what was independently read.

No Simulator change is involved. For the live acceptance run use
`2e8435ee912bd0bf0587c33e16fb1172ce4737a7`, Gameplay v3, Journal 6,
candidate codec 2, GroupPack 1 and HPO Source 13. Keep the acting participant
scope pinned by Simulator spec 07 section 21.1. Replay and optimizer state
do not flow into inference. Run IDs, seeds, and inventory remain control data.

## Alternatives and consequences

One tensor per array uses a large pickle and ZIP directory for many small
decision operands. The measured 54,032-array prototype serialized prepacked
groups in 0.037 s and separate views in 0.64 s. Grouped storage adds a slab
allocation and one copy of the data. Acceptance times include both packing and
the full durable write. Full read verification remains useful for archives
and diagnosing corruption and is intentionally selectable per execution.
Normal acquisitions can detect malformed structure and mismatched bindings.
Undetected same-size content corruption is a tradeoff of skipping SHA checks.

The existing generic SQLite submit contract can serve arbitrary bytes, so
skipping its decode globally would lose validation at that boundary. Preserve
that boundary and use the producer-owned result only for Native output. Full
audit remains available against its final stored bytes.

## Verification

Review this design before dependent code. Implement and verify the full PT
migration before changing Native registration, insertion and publication.
Review correctness and architecture conformance independently after code is
stable. Verify G0 and post-Adam round trips, the next update, hash mode and
read counts, old-format rejection, LightGBM, atomic failure cases, and full
Pack/Source audits. Compare decoded trajectories and PPO operands against
`8b7576a`. Run the exact Model5 W8 workload from the approved plan for two
continuous generations and a same-build third generation, evaluation and
audit. Run two opposite-order pairs each at 256 and 512 games and a separate
center-80% FIFO diagnostic. Record the individual values, medians and resource
measurements alongside the actual runtime identities and any unavailable
evidence. [Verification record](../verification/neural-pt-persistence.md)

## Adoption

Adopt PT persistence for new neural PPO runs and the Native collection
publication path described above. The acceptance criterion for storage
performance is the aggregate time for the measured storage stages and its
effect on generation publication. Both decreased in the matched 256- and
512-game trials, including synchronized checkpoint writes. The current
Native path saves each committed update and applies the configured retention
policy after publication. The FIFO rate remains a separate throughput goal.
The CUDA resume, checkpoint evaluation, Source audits and trajectory and PPO
operand comparisons support the adoption decision.
[Acceptance results](../verification/neural-pt-persistence.md#採用判定)
