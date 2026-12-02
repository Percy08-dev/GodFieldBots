# 0104 Producer seal for staged collection copies

## Context

Native PPO and HPO6 seal the original GroupPack SQLite database after
completing the writer transaction and its WAL. The producer holds the closed
database read-only and records its size and physical digest. Staged
publication then copies that original and the pending descriptor to ext4.
Opening the private copy with SQLite repeated the logical index construction,
JSON conversion, and digest checks. This step took about 168 ms in the
512-game measurements of [ADR0103](0103-opt-in-native-resource-diagnostics.md).

## Decision

The publisher uses the sealed original and the outcome of its own copy
operations. It pins the written files, checks the actual byte count and file
identity through installation, and compares the pending descriptor bytes
before exposing the final names. It registers the same seal in the catalog
through the existing exclusive transaction and hands the learner the
installed readonly database and pending descriptor owner.

This decision applies to the private tmpfs-to-ext4 copy. It removes the
publisher's destination SQLite inspection and logical digest reconstruction.
It adds no content hash or change to the stored formats. Saved-data readers
and audits use their existing checks when acquiring data. The Simulator
remains pinned to `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`, Gameplay API
v3, Journal 6, candidate-columns-v2 and sqlite-group-pack-v1.

## Failure and resume

The publisher still rejects failed or incomplete I/O, mismatched sizes,
replacement or modification detected by the held file metadata, an
incorrect descriptor, and catalog or namespace conflicts. A write that
reports success but silently changes database bytes can now reach the
installed path. Saved verification checks the stored seal and
`--verify-hashes` verifies the complete database digest when required.
An audit can therefore detect same-size corruption even when publication
succeeded. Same-boot resume continues to use the original committed
collection files.

## Alternatives

Repeating the complete SQLite metadata inspection in the publisher creates
Python objects that the learner does not consume. Re-reading the entire
copy for a second physical hash would add I/O and CPU work to every
collection. Independent saved-data verification provides that check on
request, while the publisher retains file ownership and I/O validation at
the copy boundary.

## Verification

The 209 focused Python checks covered copy and namespace failures, exclusive
catalog registration, descriptor bytes, and saved readers. Ruff and scoped
mypy passed. A fault test proved that explicit saved checksum verification
rejects injected same-size Pack corruption with an intact seal. An 8-game
fresh update and an 8-game same-boot resume passed full Source and hash audits.

Two pairs of fresh 512-game Model5 W8 HPO6 runs alternated `3e0ed3a` and
`949eeab` using seed 17, the same Native wheel, CUDA device, ext4 HDD, and
pinned Simulator. Every run passed saved Source checksum verification.
Paired actions, candidate tables, and natural outcomes matched across
10,795 actions and 8,477 model decisions. The maximum absolute model-score
difference was below `8e-7`.

| Interval | Baseline median | Producer-seal copy median |
| --- | ---: | ---: |
| Copy-side SQLite inspection | 186 ms | 0 ms |
| HDD publication excluding catalog registration | 236 ms | 48 ms |
| Catalog registration | 400 ms | 404 ms |
| Last model result through collection return | 1,579 ms | 1,381 ms |
| Entire collection | 9,375 ms | 8,813 ms |

The post-processing interval shortened by 238 ms and 158 ms in the two
pairs. The comparison covers fresh first updates. Raw traces, Source
verification reports, comparisons, and reproduction scripts are stored
under `/mnt/gf_data/v7-trust-sealed-copy-20261202/`.
