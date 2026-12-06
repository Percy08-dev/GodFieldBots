# Native HPO Generation Control Sync Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development and focused TDD.

**Goal:** Coalesce synchronization of the three mutable Native HPO generation commit files while keeping the existing update and inference authority boundaries.

**Architecture:** Reuse the owned retirement group's held-directory barriers for mutable control writes. The registry publishes the generation only after the contents and all three write receipts are confirmed.

**Tech stack:** Python 3.14, pinned Native HPO6 wheel, ext4, pytest.

**Spec:** [Native HPO の世代確定ファイルをまとめて同期する](../specs/2026-12-06-native-hpo-generation-control-sync-design.md)

## Task 1. Group the generation's final writes

**Files:** `src/gf_training/hpo_owned_lineage.py`, `src/gf_training/rust_player_registry.py`, and focused owned-writer or Native HPO lineage tests.

- [x] Write failing tests for grouped control bytes and receipts and a final barrier fault with no model publication or live generation promotion.
- [x] Add the owned writer method and use it for the Native HPO mutable trio. Preserve the single writer path for ordinary PPO and the existing retirement API and failure boundaries.
- [x] Run focused tests, independent correctness and architecture conformance, and the actual v9 CUDA comparison.

## Task 2. Record and integrate

**Files:** architecture, accepted ADR, verification record.

- [x] Record the measured timing, fault case and runtime constraints. Verify preset pins and the normal launch. Root commits and integrates only the stated files.
