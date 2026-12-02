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

## Verification

Focused Python checks passed 168 cases with six opt-in probes skipped.
Ruff and scoped mypy passed. The supplementary HPO progress suite reproduced
the same eight existing fixture failures on the baseline and candidate.
The isolated match progress test passed for both with local IPC available.

The Model5 W8 HPO6 candidate completed an 8-game fresh update and an 8-game
same-boot resume in default mode. Both passed independent full Source and
hash audits, with no accounting or CUDA snapshot files. An explicit
diagnostics run also completed eight games and passed the same audit.
It wrote one accounting record and one CUDA record containing the six
samples expected from the fresh update and its retirement.

Two alternating pairs of fresh 512-game runs compared `4bd4c88` and
`627c8f8` with seed 17, the same Native wheel, CUDA device, ext4 HDD, and
pinned Simulator. All runs passed the saved Source checksum audit.
Each pair had identical actions, candidate tables and natural outcomes
across 10,795 actions and 8,477 model decisions. The maximum absolute
model-score difference was below `8e-7`.

| Interval | Previous median | Default diagnostics off |
| --- | ---: | ---: |
| Resource diagnostic sampling and writes after collection | 535 ms | 0 ms |
| Catalog registration | 396 ms | 465 ms |
| Last model result through collection return | 2,059 ms | 1,597 ms |
| Entire collection | 9,374 ms | 9,076 ms |

The post-processing interval shortened by 467 ms and 457 ms in the two
pairs. The comparison covers fresh first updates in default mode. The debug
run verifies output and Source continuity.

Traces, audits, the comparison, and reproduction scripts are stored under
`/mnt/gf_data/v7-debug-resource-diagnostics-20261202/`.
