# 0119: Zstandard for Native PPO rollout files

- Status: Accepted
- Date: 2026-12-04
- Decision owner: root
- Review: Architecture review approved the design before implementation.

## Context

Native PPO writes one numerical batch per committed update. A Model5 W8 parent
retained 750 rollout payloads totalling 102.06 GiB. Seven samples compressed
with zstd level 3 shrank from 863.35 MiB to 36.25 MiB. A streaming prototype
matched all 66,388 arrays in a saved batch after decompression.

## Decision

- The Native PPO numeric writer compresses the sequential Torch output at
  level 3 before sending bytes to the existing temporary file. Hash and
  synchronize the compressed bytes and use the existing atomic publication
  and identity receipt. Finish the compressor before publishing the payload
  or JSON. The live learner consumes its existing in-memory rollout.
- Keep the Torch payload format and use the canonical basename
  `rollout.pt.zst`. The descriptor's `file` selects the reader and its `size`
  and SHA-256 keep their meaning for the actual stored bytes. A compressed
  descriptor additionally records `archive_bytes` for the reader's memory
  reservation. Keep the existing
  `rollout.pt` descriptor and reader for historical and other producers.
  Weights and resume files use the existing checkpoint codec.
- Cold numerical acquisition expands the archive into a seekable Linux
  memory-backed file within the existing decode reservation. Bound the
  allocation by the recorded archive size and include its overlap with
  Torch's decoded tensors. Use the standard zstd decoder and the existing
  Torch archive validation. A read or decode error propagates through the
  existing owner. Control-only audit uses the recorded file identity,
  length and optional SHA-256 through the current path.
- Python and Native control readers accept both canonical rollout basenames.
  Tools follow the committed inventory. Train inputs, Source ownership,
  simulator contracts and saved policy state are preserved. Published
  configuration files and existing run artifacts stay byte-for-byte intact.
  The current Model5 launch uses the pinned wheel for collection. Python
  owns rollout I/O in completion, continuation and Source audits. Check
  entry validation and the numerical and physical readers with that wheel.
  Consumers of the shared Native metadata reader require its matching
  implementation when reading new compressed artifacts.

## Alternatives and consequences

Compressing an already persisted archive would write the full archive first.
Building the complete uncompressed archive in memory before compression
would add a full-batch staging allocation to live updates. Streaming allows
compression and disk I/O in the existing publisher. Compressed readback adds
CPU time and transient memory in cold numerical operations.

## Verification

Exercise the real writer, both reader variants, failure and publication
behavior, source/audit inventory and Native metadata. Compare synchronized
saves and reopened reads of the same representative Model5 batches on
`/mnt/gf_data`. Record sample selection, cache conditions, size, wall time
and measurement limitations. [HDD comparison](../verification/native-ppo-rollout-zstd.md)
