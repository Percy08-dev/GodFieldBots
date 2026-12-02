# 0102 OS writeback for staged collection publication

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
