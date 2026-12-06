# Native HPO Prejoin Retirement Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development. Review each task before acceptance.

**Goal:** Launch the next trial's existing Native Create tasks while the parent retires old checkpoint files, on the explicit successor preset.

**Architecture:** The recorded HPO operating option configures a dedicated collection workspace. The committed generation owns one deferred retirement. The match pump releases Join after both parent retirement and Journal registration.

**Tech stack:** Python 3.14, uv, the pinned Native wheel and Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`.

**Spec:** [Native HPO の試合作成と旧チェックポイント整理の並行](../specs/2026-12-06-native-hpo-prejoin-retirement-design.md)

## Task 1. Parse and retain the workspace option

**Files:** `src/gf_cli/hpo_config.py`, `src/gf_training/hpo_lineage.py`, focused HPO configuration tests.

- [x] Write a failing load/materialize/reopen test for the optional `operating.prejoin_retirement_workspace_bytes`, and negative tests for invalid type, overbudget and ineligible profile. Preserve byte-identical effective materialization when absent.
- [x] Normalize and validate the option only on Native HPO6 at fresh and persisted configuration readers. Use the existing producer and config identities. Do not change the accepted Rust wheel.
- [x] Run HPO config, Source and native runtime tests and verify against the release catalog. Record development-wheel identity failures separately from the pinned public launch.

## Task 2. Control the committed boundary and prejoin sequencing

**Files:** `src/gf_training/{ppo_run,rust_player_learning,rust_player_registry,rust_player_collection,rust_player_matches}.py`, `src/gf_cli/rust_player_evaluation.py` if needed for the existing evaluation predicate, and focused ownership/coordinator tests.

- [x] Pin the serial path for pause, due evaluation, terminal, insufficient storage or Source room, and non-prejoin collections. Cover successful native allocation, shared-budget fallback before launch, and in-flight failures or task cancellation after launch.
- [x] Allow HPO operations to register one pending physical retirement after old consumers and the Source have settled. Use the existing stop evaluation, with fresh storage measurement after serial fallback where necessary.
- [x] Select the configured workspace before actual writer/server side effects. Use current prejoin launch and a same-thread completion hook. Positively settle retirement and Journal registration before Join and preserve the original managed error cleanup.
- [x] Verify the old Native, non-native, resume and evaluation paths. Independent correctness and architecture conform to the accepted design.

## Task 3. Publish and verify the new entry

**Files:** new HPO and base TOMLs, preset catalog, ADR, architecture and verification.

- [x] Register the successor of compact Eager v8 with an 8 GiB explicit writer workspace and new destinations. Preserve the preceding release's configured behavior.
- [x] Check loader, original effective snapshot parity, and the normal CUDA launch for candidate and bounded comparison workloads. Actual timing metric starts after one PPO update and ends at all games' terminal events. Verify the cold audit and targeted failure handling.
- [x] Record results, include the real launch command, and commit only verified files in the current local checkout.
