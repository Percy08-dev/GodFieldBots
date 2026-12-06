# Native HPO Update Transition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Shorten the time from the PPO optimizer finishing to the next training decisions on the normal Native HPO6 entry, including the published compact Eager preset.

**Architecture:** Keep the published checkpoint, lineage, protection policy, and simulator contracts. Group retirement durability barriers under the existing run owner, improve the storage walk with fresh measurements, and evaluate reusing native prejoin to overlap independent work.

**Tech Stack:** Python 3.14, uv, Rust/Tokio, ext4, CUDA, pytest.

**Spec:** [Native HPO の更新間隔を短縮する設計](../specs/2026-12-06-native-hpo-update-transition-design.md)

## Global Constraints

- Use the pinned Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`, its current accepted contract, and the existing Native wheel for the Python-only paths.
- Preserve published preset bytes and user-local changes. If release-specific configuration is needed, start at the existing release and register a successor. The existing HPO preset must work with the adopted runtime through `gf-bots hpo run --config`.
- Each mutation uses the actual same-thread parent owner. Preserve protected artifacts and per-file v1 records, and keep unconfirmed persistence ineligible.
- Each stage receives independent architecture/correctness review and a bounded verification record. Run performance comparisons one at a time on the same physical environment.

## Review Focus

- Failure after intent or receipt has become visible but before durability confirmation.
- Full per-file fallback when only the combined peak exceeds configured parent or Source capacity.
- Capacity inventory with hard links, symlinks, disappearing files, directory replacement, and shared catalog sidecars.
- Stop, pause and live evaluation before the next collection is admissible; exact Create and Join ownership on cancellation.
- Real time to the first learner decision under the configured runtime, including checkpoints, durability, and Journal registration.

## Task 1: Group Native HPO6 retirement by generation

**Files:** `src/gf_training/{hpo_lineage,hpo_owned_lineage,rust_player_retention,rust_player_registry}.py`, `tests/test_rust_player_retention.py`.

- [x] Add failing tests for multiple declared files with independently valid intent/receipt pairs, a failure at the final replacement/sync, and capacity fallback. Run the focused retirement suite.
- [x] Implement immutable control writes with shared ancestor sync barriers using the existing owned writer. Expose completion only after the final batch barrier. Keep the per-file path and point HPO6 generation retention at the new grouped path when pre-admitted.
- [x] Run focused retirement, mutation ownership and restore tests. Independently review the implementation and verify the expected per-file records with the saved cold reader. Measure the production code before and after on ext4.

## Task 2: Preserve fresh capacity observations and reduce walk cost

**Files:** `src/gf_training/ppo_run.py`, focused coordinator/storage tests.

- [x] Review the descriptor-based read-only walk before integrating it. Pin stable counts, symlink rejection including original root ancestry, hardlink/cross-root deduplication, error and deadline semantics, disappearing entries, and safe descriptor cleanup.
- [x] Integrate the walk at the existing HPO owned-storage entry points. Keep each actual capacity observation and underlying roots; avoid a new quota or an incremental counter. Run the narrowly scoped regressions and measure alternating scans with the saved long parent.

## Task 3: Verify prejoin overlap against serial adoption

**Files:** `src/gf_training/{ppo_run,rust_player_learning,rust_player_registry,rust_player_collection,rust_player_matches}.py`, focused Native HPO coordinator and match tests.

- [ ] Review the exact proposed ownership, headroom, admission and fallback before edits. Write failures for early Create followed by retirement error, for terminal/pause/evaluation, and for a writer grant without overlap capacity.
- [ ] Route eligible HPO6 prejoin through distinct ownership of Create and old file retirement after publication. Journal readiness and successful retirement both precede Join. Preserve normal timing for evaluation, tight capacity, non-prejoin, and stop paths.
- [ ] Compare with serial adoption in fixed 256-game rounds that retire two and four files. Measure optimizer completion to first learner decision and full update period. Verify saved Source/audit and pause/resume. Only use the candidate as the default if the real launch and fault gates pass and it improves the relevant interval.

## Task 4: Release

**Files:** `docs/architecture.md`, an ADR and verification record, launch/preset documentation as needed.

- [x] Run static preset checks on the clean accepted workspace and exercise the actual compact Eager configuration and launch path. Use isolated destinations for bounded experiments and preserve all referenced public settings.
- [ ] Record runtime scope, timing and failure/recovery evidence, residual work, and completion status. Root stages and commits only the accepted milestone files, then integrates them without changing the user's other edits.
