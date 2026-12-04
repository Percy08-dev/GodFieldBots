# 0120: Zstandard for Native PPO rollout manifests

- Status: Accepted
- Date: 2026-12-04
- Decision owner: root
- Review: Architecture review approved the design before implementation.

## Context

After ADR0119, the rollout tensor payload is compressed on the Native PPO
write path. The 750 rollout manifests in a Model5 W8 parent occupy 4.44 GiB.
Three manifests compressed with zstd level 3 shrank by about 90%.

## Decision

- The same Native writer serializes the existing canonical JSON into one
  zstd level-3 frame before writing the temporary file and publishing
  `rollout.json.zst`. Reuse the bounded JSON codec used for HPO updates.
  The writer replies with the actual stored size, SHA-256 and file identity.
  The generation and Source bind the physical basename and hash in the
  existing `numeric_files` map and `numeric_sha256` control.
- Resolve the manifest from the committed file map when it is available.
  For standalone tools with a directory only, use its canonical compressed
  basename when present and the legacy basename otherwise. Use the extension
  for decoding. The original reader and checksum semantics apply to old
  files and to the writers that produce them. There is no rewrite of saved
  runs or change to preset files.
- Live Source verifies the already-open file before the update and learns
  from its existing in-memory operands. Sealed audits and numerical readers
  verify the stored bytes before decoding. Bound the codec's bytes, window
  and parsed JSON through the existing limits and reservations. The JSON
  schema, inputs, learning semantics and simulator contract are preserved.
- Continue to use the Model5 preset's pinned wheel for its Python-owned
  rollout I/O. The shared Python numerical readers and saved-input tools
  accept both names. Earlier Native structured staging, legacy run contracts
  and Dataset4 read the plain schemas their own writers produce.

## Alternatives and consequences

Periodic archival compression would first write uncompressed data and would
require a second publication step. Retaining a plain copy would consume the
same storage as today. Compression at publication adds codec CPU time, and
the bounded decoder restores the same JSON for diagnostics and audits.

## Verification

Test the native publication and live Source checks, legacy and compressed
readers, corruption and inventory handling, and saved-input diagnostics.
Compare paired writes and reopened reads with the same actual Model5
manifests on `/mnt/gf_data`. Record hashes and sizes, wall time, CPU time,
cache conditions and scope. [HDD comparison](../verification/native-ppo-rollout-json-zstd.md)
