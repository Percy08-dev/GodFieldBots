"""Revision-pinned public card features for the offline initial-hand study."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gf_common.card_instance import catalog_metadata, parse_card_instance_contract, reviewed_specs
from gf_common.card_instance_validation import catalog as validate_catalog

Catalog = Mapping[str, Mapping[str, Any]]
HAND_SIZE = 9
RUN_ACTIONS = (Path(__file__).resolve().parents[2] / "configs" / "actions" /
               "card-instance-v3-shared-server-grouped-v7.toml")
RUN_CONTRACT = parse_card_instance_contract(
    tomllib.loads(RUN_ACTIONS.read_text(encoding="utf-8"))["actions"]["action_contract"])
SCALARS = {
    "attack": 40.0,
    "defense": 40.0,
    "price": 20.0,
    "mp_cost": 10.0,
    "hit_rate": 100.0,
    "additional_attack": 1.0,
}
ABILITY_SCALES = {"boostMP": 10.0, "boostMPAndAddCurse": 10.0, "boostCP": 20.0}
DEFAULT_ABILITY_SCALE = 40.0
# Public semantics in the run's pinned 09-gameplay-rules.md. A key joins the
# trigger, target (where specified), and effect so independent values cannot
# accidentally be attached to a different branch of the effect.
RULES = {
    "magical-stick": {
        "attack:after_miracle_payment:own:remaining_mp_multiplier": 2.0,
        "attack:after_miracle_payment:own:spend_remaining_mp": 1.0,
        "attack:after_miracle_payment:explicit_self_or_opponent": 1.0,
    },
    "aura": {"sequence:attack_prefix_only:attack_multiplier": 2.0},
    "mirage": {
        "sequence:self_and_previous:reset_attack_attribute": 1.0,
        "sequence:mirage_copy_count:scales_attack_rounds": 1.0,
    },
    "strength-powder": {"sequence:requires_same_sequence_active_artifact_weapon_role": 1.0},
    "dangerous-pestle": {
        "attack:living_mortar_holder:uniform_eligible_holder:light_direct_damage": 99.0 / 40,
        "attack:no_living_mortar_holder:uniform_either_seat:normal_attack": 1.0,
    },
    "dangerous-mortar": {"attack:pestle_in_play:living_holder_can_be_targeted": 1.0},
    "thump-thump-tear": {
        "utility:explicit_target:branch_heal:hp_gain": 10.0 / 40,
        "utility:explicit_target:branch_damage:hp_damage": 10.0 / 40,
    },
    "heaven-herb": {
        "utility:explicit_target:joint_effect:mp_gain": 20.0 / 10,
        "utility:explicit_target:joint_effect:add_heaven": 1.0,
    },
    "goddess-s-soap": {"utility:remove_learned_miracle_instances:count": 2.0 / 9},
    "nocturnal-broom": {"utility:remove_unlearned_artifact_instances:count": 3.0 / 9},
    "dreaming-hat": {
        "defense:after_damage_before_hp0:own:set_dream": 1.0,
        "defense:after_damage_before_hp0:own:redraw_owned_including_learned": 1.0,
    },
    "sun-amulet": {"reaction:hp_zero_before_ascension:own:restore_hp": 10.0 / 40},
    "ascension-bow": {
        "reaction:ascension:opponent:attack_value": 30.0 / 40,
        "reaction:ascension:opponent:hit_rate": 75.0 / 100,
    },
}
STANDALONE_UTILITY = frozenset((
    "smile-dew", "heart-dew", "romance-water", "galaxy-geyser",
    "smile-flower", "heart-flower", "romance-fragrance", "spring", "treasure",
    "thump-thump-tear", "heaven-herb", "tone", "song", "smile-shell", "heart-shell",
    "goddess-s-soap", "nocturnal-broom", "guardian-pot", "release",
))
RULE_SOURCES = {
    "sequence": "09-gameplay-rules.md §§9.1–9.2 and §16.2",
    "magical-stick": "09-gameplay-rules.md §13.1.1",
    "dangerous-pestle / dangerous-mortar": "09-gameplay-rules.md §13.3",
    "utility / CutCost": "09-gameplay-rules.md §§17.5.2–17.5.4 and "
                         "card-definition-classification-v2.md §4",
    "dreaming-hat": "09-gameplay-rules.md §18.4.1",
    "sun-amulet / ascension-bow": "09-gameplay-rules.md §§22.1–22.4, "
                                "public-ja-v4 ascension-bow.effect_text for 75%/30",
}


@dataclass(frozen=True)
class CardTable:
    ids: tuple[str, ...]
    values: NDArray[np.float32]
    columns: tuple[str, ...]
    metadata: dict[str, Any]
    index: dict[str, int]
    sort_rank: NDArray[np.intp]


def load_catalog(path: Path) -> dict[str, dict[str, Any]]:
    """Validate both the normative catalog version and its canonical content."""
    source = json.loads(path.read_bytes())
    return validate_catalog(source, action_contract=RUN_CONTRACT)


def _table(ids: tuple[str, ...], values: NDArray[np.float32],
           columns: tuple[str, ...], metadata: dict[str, Any]) -> CardTable:
    # Equal projected rows receive equal sort rank. Stable hand sorting then
    # depends only on the features visible to the corresponding experiment arm.
    _, rank = np.unique(values, axis=0, return_inverse=True)
    return CardTable(ids, values, columns, metadata, dict(zip(ids, range(len(ids)), strict=True)),
                     rank)


def _statics(card: Mapping[str, Any]) -> dict[str, float]:
    fields = {}
    classification = card["classification"]
    for field, value in (
        ("kind", card["kind"]),
        ("attribute", card.get("attribute")),
        ("ability", card.get("ability")),
        ("definition_class", classification["definition_class"]),
        ("miracle_subclass", classification.get("miracle_subclass")),
        ("curse", card.get("curse", {}).get("id")),
        ("guardian", card.get("guardian", {}).get("id")),
    ):
        if value is not None:
            fields[f"{field}:{value}"] = 1.0
    fields.update((f"use_role:{role}", 1.0) for role in classification["use_roles"])
    for key, scale in SCALARS.items():
        # Include the value column whenever the attribute is defined, including
        # a literal zero or False. An absent attribute has a zero presence bit.
        if key in card:
            fields[f"{key}:present"] = 1.0
            fields[f"{key}:value"] = card[key] / scale
    if "ability_value" in card:
        ability = card["ability"]
        scale = ABILITY_SCALES.get(ability, DEFAULT_ABILITY_SCALE)
        fields[f"ability_value:{ability}:present"] = 1.0
        fields[f"ability_value:{ability}:value"] = card["ability_value"] / scale
    extra = dict(RULES.get(card["definition_id"], {}))
    if card["definition_id"] in STANDALONE_UTILITY:
        extra["utility:single_card_public_contract"] = 1.0
    if "cost_cut" in classification["use_roles"]:
        extra["sequence:immediately_preceding_miracle:waive_mp_and_suppress_own_effect"] = 1.0
    if card["definition_id"] == "spiritual-doll":
        extra["sequence:requires_miracle_no_standalone_role"] = 1.0
    fields.update((f"rule:{name}", value) for name, value in extra.items())
    return fields


def make_static(catalog: Catalog) -> CardTable:
    ids = tuple(sorted(catalog))
    owned = [card for card in ids
             if catalog[card]["classification"]["definition_class"] == "owned_card"]
    projected = {card: _statics(catalog[card]) for card in ids}
    columns = tuple(sorted({key for card in owned for key in projected[card]}))
    values = np.array([[projected[card].get(key, 0.0) for key in columns] for card in ids],
                      dtype=np.float32)
    coverage = {column: sum(column in projected[card] for card in owned) for column in columns}
    text_cards = [card for card in owned if "effect_text" in catalog[card]]
    metadata = {
        "source": catalog_metadata(RUN_CONTRACT),
        "source_revision": RUN_CONTRACT.simulator_revision,
        "source_spec_sha256": {
            name: digest for name, digest in reviewed_specs(RUN_CONTRACT).items()
            if name.rsplit("/", 1)[-1] in (
                "09-gameplay-rules.md", "07-external-interfaces-adapters.md",
                "card-definition-classification-v2.md",
            )
        },
        "owned_definitions": len(owned),
        "feature_columns_from": "public catalog owned-card definitions; no game outcomes",
        "static_columns": len(columns),
        "unique_owned_vectors": len(np.unique(values[[card in owned for card in ids]], axis=0)),
        "column_owned_coverage": coverage,
        "numeric_divisors": SCALARS,
        "ability_value_divisors": ABILITY_SCALES,
        "other_ability_value_divisor": DEFAULT_ABILITY_SCALE,
        "additional_rule_columns": [key for key in columns if key.startswith("rule:")],
        "rule_coverage": {card: sorted(key.removeprefix("rule:") for key in projected[card]
                                       if key.startswith("rule:"))
                          for card in owned if any(k.startswith("rule:") for k in projected[card])},
        "rule_sources": RULE_SOURCES,
        "omissions": {
            "effect_text_owned": len(text_cards),
            "effect_text_without_curated_rule_owned": [
                card for card in text_cards
                if not any(k.startswith("rule:") for k in projected[card])
            ],
            "raw_text": ["display_name", "effect_text", "curse.name", "curse.description",
                         "guardian.name", "guardian.description"],
            "other": [
                ("Unstructured branches, timing, target constraints and combination rules "
                 "outside the cited typed subset are not parsed from prose."),
                ("Branch odds are omitted when not specified; printed hit_rate is a nominal "
                 "field, not a situational hit chance."),
                ("The archive already validates initial miracles as unused and artifacts "
                 "with no state field. There is no state variation to fit."),
                "No private drop-rate, candidate list, dynamic effect, or game legality input.",
            ],
        },
    }
    return _table(ids, values, columns, metadata)


def make_table(catalog: Catalog, vocabulary: Iterable[str], arm: str, *,
               static: CardTable | None = None, seed: int = 17) -> CardTable:
    if arm not in ("Matrix-ID", "Matrix-Static", "Matrix-Full", "Full-shuffled"):
        raise ValueError(f"Unrecognized card feature arm: {arm}")
    if arm != "Matrix-ID" and static is None:
        static = make_static(catalog)
    if arm == "Matrix-Static":
        assert static is not None
        return static

    ids = tuple(sorted(catalog)) if static is None else static.ids
    keys = tuple(sorted(set(vocabulary)))
    # Index into the public table by all catalog IDs, but allocate one-hot
    # columns only for cards seen in the relevant Train subset.
    row_by_id = {card: index for index, card in enumerate(ids)}
    one_hot = np.zeros((len(ids), len(keys)), dtype=np.float32)
    one_hot[[row_by_id[key] for key in keys], np.arange(len(keys))] = 1.0
    columns = tuple(f"id:{key}" for key in keys)
    info = {
        "arm": arm,
        "id_columns": len(keys),
        "unknown_id_value": "all-zero ID block; known static card information retained",
    }
    if arm == "Matrix-ID":
        return _table(ids, one_hot, columns, info)

    assert static is not None
    values = static.values
    if arm == "Full-shuffled":
        values = values.copy()
        owned = np.array([row_by_id[card] for card in ids
                          if catalog[card]["classification"]["definition_class"] == "owned_card"])
        assignment = np.random.default_rng(seed).permutation(owned)
        values[owned] = static.values[assignment]
        info.update(shuffle_seed=seed, unchanged_static_assignment=int((owned == assignment).sum()))
    features = np.column_stack((one_hot, values))
    return _table(ids, features, columns + static.columns, static.metadata | info)


def encode_hands(hands: Sequence[Sequence[Sequence[str]]], index: Mapping[str, int]) -> NDArray[np.int64]:
    """Map ordered card instances to table rows without accumulating counts."""
    if not len(hands):
        return np.empty((0, 2, HAND_SIZE), dtype=np.int64)
    if any(len(pair) != 2 or any(len(hand) != HAND_SIZE for hand in pair) for pair in hands):
        raise ValueError("Expected two ordered hands of nine cards per game")
    return np.array([[[index[card] for card in hand] for hand in pair] for pair in hands],
                    dtype=np.int64)


def sort_hands(indices: NDArray[np.int64], sort_rank: NDArray[np.intp]) -> NDArray[np.int64]:
    order = np.argsort(sort_rank[indices], axis=-1, kind="stable")
    return np.take_along_axis(indices, order, axis=-1)
