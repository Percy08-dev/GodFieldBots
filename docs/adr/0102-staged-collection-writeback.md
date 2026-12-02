# 0102 OS writeback for staged collection publication

[ADR0103](0103-opt-in-native-resource-diagnostics.md) makes the resource
diagnostic writes described here opt-in.
[ADR0104](0104-staged-copy-producer-seal.md) supersedes the private-copy
SQLite inspection for staged publication.

## Context

Native PPO and HPO6 stage collection work on tmpfs and copy the sealed SQLite
Pack and its pending descriptor to dedicated ext4. On a 512-game Model5 HPO6
baseline, the publisher spent 477 ms in file synchronization and 316 ms in
directory synchronization. Part of that wait overlapped the private-copy
metadata check. The user accepts losing collection data that is still pending
OS writeback when the system stops unexpectedly.

## Decision

On successful staged publication, the writer copies the closed SQLite Pack
and its pending descriptor, checks the private copy, claims the destination
exclusively, installs both files and commits the existing SQLite catalog
transaction. The writer pins the original and copied files to complete the
handoff, and Source ownership still binds to the installed files.
The OS writes back the collection files and the directory changes.
The catalog retains its existing SQLite `synchronous=FULL` setting.

This decision supersedes the successful-path file and directory synchronization
in [ADR0065](0065-staged-native-collection-storage.md). The producer still
finishes the WAL before making the original immutable and issuing its seal.
The direct storage path, failure cleanup, checkpoint writes, and collection
accounting and CUDA diagnostic writes use their existing paths. This decision
adds no setting or persisted schema. It preserves the pinned Simulator
`2e8435ee912bd0bf0587c33e16fb1172ce4737a7`, Gameplay API v3, Journal 6,
candidate-columns-v2 and sqlite-group-pack-v1.

## Failure and resume

The writer reports copy, installation and catalog errors returned during
publication. The OS may report delayed writeback errors after that boundary.
System interruption can lose or damage any collection files still awaiting
writeback, including files referenced by a committed catalog row or update.
It can also lose a newly installed catalog directory entry. A stale catalog
row grants no Source authority. There is no automatic replay or repair of an
interrupted collection. Exclusive path and catalog checks still apply to a
retry at the same location.

The supported resume boundary remains an explicitly paused, committed update
within the original boot and deadlines. Resume and parent audits require the
referenced collection files and reject missing artifacts. Explicit checksum
verification is available to check for payload corruption.

## Alternatives

Keeping the synchronous publication in ADR0065 would retain confirmation of
disk writeback before the learner starts. Starting the learner before
publication completes would require competing lifetimes for the immutable
tmpfs original and a new boundary for update commitment. OS writeback
achieves the requested publication policy through the existing owner and
transaction boundaries.

## Verification

The 204 focused Python checks covered staging, catalog conflicts, missing
files, copy/install errors, and config. Ruff and scoped mypy passed. An
8-game fresh update and an 8-game same-boot resume passed independent full
Source and hash audits. The fault tests simulate deleted or incomplete files.

Two alternating pairs of 512-game fresh Model5 W8 HPO6 runs compared
`8431da7` with `bcf6067` on the same ext4 HDD, CUDA device, pinned Simulator,
seed 17, and Native wheel. Each run had 10,795 actions and 8,477 model
decisions. Paired actions, candidate tables and outcomes agreed. Model
logprob and value differences stayed within `6e-7` absolute. Each run
passed the saved Source checksum verification.

| Interval | Baseline median | OS writeback median |
| --- | ---: | ---: |
| Staged HDD publication | 994 ms | 651 ms |
| Publisher explicit file and directory synchronization | 789 ms | 0 ms |
| Catalog commit | 170 ms | 448 ms |
| Post-collection accounting and CUDA sampling | 219 ms | 470 ms |
| Last model result through collection return | 2,137 ms | 2,055 ms |
| Entire collection | 9,889 ms | 9,552 ms |

Publication was 397 ms and 288 ms faster. The full post-processing interval
was 322 ms faster in the first pair and 157 ms slower in the second. The
catalog commit and later control writes had longer waits in the altered
runs. The comparison characterizes fresh first updates and leaves
steady-state throughput unmeasured.

Raw traces, Source verification reports, the paired summary and reproduction
scripts are stored under `/mnt/gf_data/v7-staged-collection-writeback-20261202/`.
