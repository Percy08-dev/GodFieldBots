# 0103 Opt-in native resource diagnostics

## Context

The native training host saved a Source memory accounting snapshot after each
collection and HPO6 CUDA allocator samples at six lifecycle boundaries. The
two post-collection writes took a median 470 ms in the staged-writeback arm
of [ADR0102](0102-staged-collection-writeback.md). Each write synchronized
one file and traversed the directory ancestry twice. The resource snapshots
serve diagnostic inspection. Training, resume and Source audits use the
separate ownership and retirement records.

## Decision

The host collects and writes these resource snapshots only when the existing
performance diagnostics mode is active. Set both
`GF_BOTS_PERFORMANCE_DIAGNOSTICS_DIR` to an existing absolute directory
owned by the current user and `GF_BOTS_PERFORMANCE_OBSERVATION_ID` to the
observation identifier. The existing opt-in writes `accounting-*.json` and,
for HPO6, `cuda-*.json` under the training parent's `retirement/` directory,
with their original schemas and lifecycle phases. The configured diagnostic
directory receives the existing performance telemetry. The resource snapshot
files keep their existing write-failure and cleanup behavior when enabled.

The default host skips building the snapshots, querying the Torch allocator
for the samples, and writing or syncing the resource files. The actual Source
budget, device admission and required retirement evidence are evaluated by
their owners. This decision affects no persisted training formats or
Simulator integration. The current release uses Simulator
`2e8435ee912bd0bf0587c33e16fb1172ce4737a7`, Gameplay API v3, Journal 6,
candidate-columns-v2 and sqlite-group-pack-v1.

## Alternatives

Moving the existing diagnostic writes later in the normal run would continue
to perform synchronous I/O even when the samples are unused. Saving them
through the existing structured performance telemetry directory would require
new record kinds and changes to that directory's strict verifier. Gating the
original snapshot paths on explicit diagnostics keeps them available for
investigation and costs the normal path only the cached option check.
