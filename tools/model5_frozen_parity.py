"""Recompute saved selected probabilities and values with frozen learner weights."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gf_cli.hpo_config import normalized_rust_player_hpo
from gf_common.card_instance_rules import card_instance_rules
from gf_common.domain import ContractError, digest
from gf_common.hpo import selected_locations
from gf_common.rust_ppo_source import (
    NATIVE_HPO_ROLLOUT_SCHEMA,
    NATIVE_ROLLOUT_SCHEMA,
    native_rollout_schema,
)
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_models.pt import read_pt, unpack_rollout
from gf_models.sharded_arrays import read_json, rollout_manifest_path
from gf_models.structured_artifacts import load_game_inference_v4
from gf_models.structured_config import temporal_window_size
from gf_models.structured_learning import FRAME_FIELDS, pack_window
from gf_models.torch_runtime import torch_runtime
from gf_training.hpo_config import hpo_training_config
from gf_training.hpo_update_execution import finite_window_forward
from gf_training.hpo_update_planning import plan_groups
from gf_training.hpo_update_storage import read_hpo_update


def saved_operands(manifest: dict[str, Any], arrays: dict[str, Any], window: int) -> Any:
    schema = manifest.get("schema_version")
    native = "ppo_source" in manifest or schema in (7, 8, NATIVE_ROLLOUT_SCHEMA, NATIVE_HPO_ROLLOUT_SCHEMA)
    if native:
        schema = native_rollout_schema(manifest, hpo=True)
    compact = schema == NATIVE_HPO_ROLLOUT_SCHEMA
    episodes = []
    derived = {"opponent_mask", "card_category_suffix", "card_order"}
    for episode, row in enumerate(manifest["episodes"]):
        frames = []
        tables = []
        for position, frame in enumerate(row["frames"]):
            if compact:
                token, events = f"e.{episode}.f.{position}", f"e.{episode}.event-tokens.{position}"
            else:
                token, events = frame["token_prefix"], frame["event_token_prefix"]
            if native and not compact and (token, events) != (f"e.{episode}.f.{position}", f"e.{episode}.event-tokens.{position}"):
                raise ContractError("frame/token ownership path mismatch")
            frames.append(SimpleNamespace(actor=frame["actor"], episode=frame["episode"], **{
                name: arrays[f"{events if name.startswith('interval_') else token}.{name}"]
                for name in FRAME_FIELDS if name not in derived
            }))
            tables.append(SimpleNamespace(**{name: arrays[f"{token}.candidate.{name}"]
                for name in ("kinds", "targets", "numerics", "present", "offsets", "slots")}))
        episodes.append((frames, tables))
    locations = selected_locations(manifest["selection"])

    def endpoint(index: int) -> tuple[Any, Any]:
        episode, position = locations[index]
        frames, tables = episodes[episode]
        return frames[max(0, position + 1 - window):position + 1], tables[position]

    def vector(index: int) -> tuple[int, float, float, float, float]:
        episode, position = locations[index]
        selected = int(arrays[f"e.{episode}.selected"][position])
        logprob, value, advantage, target = (float(arrays[f"e.{episode}.{name}"][position])
            for name in ("old_logprob", "old_value", "advantage", "target"))
        return selected, logprob, value, advantage, target

    return SimpleNamespace(endpoint=endpoint, vector=vector, count=len(locations),
                           resident_bytes=manifest["data"]["tensor_bytes"])


def check_frozen_rows(network: Any, rollout: Any, training: Any, torch: Any) -> dict[str, Any]:
    maximum_log = maximum_value = maximum_ratio = 0.0
    cap = network.config.resources.max_owned_bytes
    with torch.no_grad(), network._packed_hpo_categories():
        for start in range(0, rollout.count, training.minibatch_size):
            logical = list(range(start, min(start + training.minibatch_size, rollout.count)))
            groups = plan_groups(rollout, logical, network.config, network.binding, training.tbptt_length,
                                 variant="microbatch", reservation_bytes=cap, layout=network.layout)
            for group in groups:
                endpoints = [rollout.endpoint(index) for index in group.indices]
                assert group.plan is not None
                if group.plan.history is None:
                    packed = pack_window(network, [frames[-1] for frames, _ in endpoints],
                                         [tokens for _, tokens in endpoints],
                                         [rollout.vector(index) for index in group.indices])
                    logs, values = network._learning_forward(packed, [1] * len(endpoints), 1,
                                                             _packed_hpo_mlp=True)
                else:
                    logs, values, packed = finite_window_forward(SimpleNamespace(network=network), rollout,
                        group.indices, endpoints, group.plan, native=False, packed=True)
                raw = packed.operands
                selected = logs.gather(1, raw["selected"][:, None]).squeeze(1)
                old = raw["vectors"][0]
                old_value = values.new_tensor([rollout.vector(index)[2] for index in group.indices])
                torch.testing.assert_close(selected, old, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(values, old_value, atol=1e-5, rtol=1e-5)
                delta = selected - old
                maximum_log = max(maximum_log, float(delta.abs().max()))
                maximum_value = max(maximum_value, float((values - old_value).abs().max()))
                maximum_ratio = max(maximum_ratio, float(delta.double().expm1().abs().max()))
    return {"decisions": rollout.count, "max_abs_logprob": maximum_log, "max_abs_value": maximum_value,
            "max_abs_ratio_deviation": maximum_ratio, "atol": 1e-5, "rtol": 1e-5}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--update", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    if args.update < 1:
        parser.error("--update starts at 1")
    state = read_json(args.run / "run.json")
    loaded = normalized_rust_player_hpo(state["effective_config"], inputs=tuple(state["config_inputs"]))
    if loaded.sha256 != state["config_sha256"]:
        raise ValueError("saved run and effective config differ")
    config = loaded.config
    model = config.model.architecture(layout=LAYOUT)
    window = temporal_window_size(model)
    if window is None:
        parser.error("this diagnostic requires a finite-window Model5 checkpoint")
    original = read_json(args.run / "generations" / f"{args.update - 1:06}.json")
    publication = read_json(args.run / "generations" / f"{args.update:06}.json")
    update = read_hpo_update(args.run, args.update, state, publication["update_sha256"])
    numeric = args.run / "numeric" / update["batch_id"]
    manifest_path = rollout_manifest_path(numeric, update["numeric_files"])
    if update["numeric_files"][manifest_path.name] != update["numeric_sha256"]:
        raise ContractError("rollout manifest digest differs from committed file inventory")
    manifest = read_json(manifest_path, expected_digest=update["numeric_sha256"])
    if manifest["snapshot_identity"] != original["snapshot_identity"]:
        raise ValueError("rollout and frozen checkpoint snapshot differ")
    rules = card_instance_rules()
    training = hpo_training_config(config.hpo_spec["training_recipe"])
    binding = replace(config.model.inference, device=args.device)
    started = time.perf_counter()
    arrays = unpack_rollout(read_pt(numeric, "rollout", manifest["data"], verify_hashes=True,
        max_bytes=config.hpo_spec["operating"]["numeric_budget_bytes"]))
    rollout = saved_operands(manifest, arrays, window)
    after_source = time.perf_counter()
    torch = torch_runtime(args.device)
    network, _ = load_game_inference_v4(args.run / "artifacts" / f"{args.update - 1:06}",
        expected_digest=original["inference_sha256"], model=model, binding=binding,
        action_config_hash=digest(asdict(config.actions)), action_contract=config.actions.action_contract, rules=rules)
    after_load = time.perf_counter()
    report = check_frozen_rows(network, rollout, training, torch)
    report.update(
        update=args.update, model_version=model.version, device=args.device,
        numeric_sha256=update["numeric_sha256"], inference_sha256=original["inference_sha256"],
        ratio_deviation_upper_bound=math.expm1(report["max_abs_logprob"]),
        source_decode_seconds=after_source - started, checkpoint_load_seconds=after_load - after_source,
        parity_seconds=time.perf_counter() - after_load,
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
