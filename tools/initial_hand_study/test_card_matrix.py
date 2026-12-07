"""Regression checks for the offline per-card encoding."""

import json

import numpy as np
import pytest

from gf_common.domain import ContractError
from tools.initial_hand_study.card_matrix import (
    encode_hands,
    load_catalog,
    make_static,
    make_table,
    sort_hands,
)


def definition(card_id, **fields):
    row = {
        "definition_id": card_id,
        "display_name": f"Display-only {card_id}",
        "kind": "sundries",
        "classification": {"definition_class": "owned_card", "use_roles": ["utility"]},
    }
    return row | fields


def test_statics_separate_missing_from_zero_and_keep_ability_values_typed():
    catalog = {
        "zero": definition("zero", attack=0, mp_cost=0, additional_attack=False,
                           ability="boostHP", ability_value=0),
        "missing": definition("missing", ability="boostHP"),
        "mp": definition("mp", ability="boostMP", ability_value=10, additional_attack=True),
        "hp": definition("hp", ability="boostHP", ability_value=10),
    }
    table = make_static(catalog)

    def value(card, column):
        return table.values[table.index[card], table.columns.index(column)]

    assert value("zero", "attack:present") == 1
    assert value("missing", "attack:present") == 0
    assert value("zero", "attack:value") == value("missing", "attack:value") == 0
    assert value("zero", "mp_cost:present") == 1
    assert value("zero", "additional_attack:present") == 1
    assert value("zero", "additional_attack:value") == 0
    assert value("mp", "additional_attack:value") == 1
    assert value("missing", "ability_value:boostHP:present") == 0
    assert value("zero", "ability_value:boostHP:present") == 1
    assert value("hp", "ability_value:boostHP:value") > 0
    assert value("hp", "ability_value:boostMP:value") == 0
    assert value("mp", "ability_value:boostMP:value") > 0


def test_matrix_preserves_order_and_repeated_rows_with_train_only_ids():
    catalog = {"x": definition("x", attack=5), "y": definition("y", attack=9)}
    table = make_table(catalog, ["x"], "Matrix-Full")
    hands = [[["y", "x", "x"] + ["y"] * 6, ["x"] * 9]]
    encoded = encode_hands(hands, table.index)
    features = table.values[encoded]
    assert features.shape == (1, 2, 9, len(table.columns))
    assert table.columns[0] == "id:x"
    assert features[0, 0, :3, 0].tolist() == [0, 1, 1]
    assert features[0, 1, :, 0].tolist() == [1] * 9
    assert features[0, 0, 0, table.columns.index("attack:value")] > 0
    with pytest.raises(ValueError, match="nine"):
        encode_hands([[["x"], ["y"]]], table.index)


def test_static_sort_rank_depends_only_on_features_and_moves_whole_rows():
    catalog = {
        "x": definition("x", attack=3),
        "y": definition("y", attack=3),
        "z": definition("z", attack=9),
    }
    table = make_table(catalog, ["x", "z"], "Matrix-Static")
    assert table.sort_rank[table.index["x"]] == table.sort_rank[table.index["y"]]
    hands = encode_hands([[["z", "y", "x"] * 3, ["y", "z", "x"] * 3]], table.index)
    sorted_hand = sort_hands(hands, table.sort_rank)
    assert sorted_hand[0, 0].tolist() == [1, 0, 1, 0, 1, 0, 2, 2, 2]
    np.testing.assert_array_equal(np.sort(sorted_hand), np.sort(hands))


def test_special_alternatives_have_separate_effects_and_explicit_target():
    catalog = {
        "thump-thump-tear": definition("thump-thump-tear",
                                       ability="boostHPOrDealDamage", ability_value=10),
        "other": definition("other", ability="boostHP", ability_value=10),
    }
    table = make_static(catalog)
    keys = ("rule:utility:explicit_target:branch_heal:hp_gain",
            "rule:utility:explicit_target:branch_damage:hp_damage")
    for key in keys:
        assert table.values[table.index["thump-thump-tear"], table.columns.index(key)] == .25
        assert table.values[table.index["other"], table.columns.index(key)] == 0
    assert not any("probability" in key for key in table.columns)


def test_shuffled_control_changes_only_owned_static_assignments():
    catalog = {c: definition(c, attack=i) for i, c in enumerate("abcdef")}
    catalog["automatic"] = definition("automatic", attack=80, classification={
        "definition_class": "automatic", "use_roles": [],
    })
    ids = list("abcdef")
    control = make_table(catalog, ids, "Full-shuffled", seed=17)
    main = make_table(catalog, ids, "Matrix-Full")
    assert main.columns == control.columns
    np.testing.assert_array_equal(main.values[:, :6], control.values[:, :6])
    assert not np.array_equal(main.values, control.values)
    np.testing.assert_array_equal(
        main.values[main.index["automatic"]], control.values[main.index["automatic"]])
    assert {tuple(row) for row in main.values[:, 6:]} == {tuple(row) for row in control.values[:, 6:]}


def test_catalog_load_rejects_unpinned_metadata(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"catalog_version": "public-ja-v5"}))
    with pytest.raises(ContractError):
        load_catalog(path)


def test_static_metadata_uses_the_run_simulator_and_catalog():
    table = make_static({"test": definition("test")})
    assert table.metadata["source_revision"] == "2e8435ee912bd0bf0587c33e16fb1172ce4737a7"
    assert table.metadata["source"]["catalog_version"] == "public-ja-v4"
    assert table.metadata["source"]["content_sha256"] == (
        "c27c3341dcb0dfdf998322071641c32e9b5f22c8651427ab81a1a49fcb15cb27")
    assert "docs/spec/09-gameplay-rules.md" in table.metadata["source_spec_sha256"]
