import hashlib
import json

import numpy as np
import pytest
import torch

from tools.in_game_study import benchmark
from tools.in_game_study.fitting import Spec, make_model


def compact_rows(ids):
    rows = len(ids)
    return {
        "game": np.asarray(ids),
        "public": np.stack((ids, ids)).T.astype(np.float32),
        "cards": np.ones((rows, 2, 18), np.uint16),
        "learned_public": np.zeros((rows, 18), np.uint16),
        "attack": np.zeros((rows, 3), np.float32),
    }


def test_sample_rows_aligns_fields_and_is_nested_across_shards(tmp_path):
    paths = [tmp_path / f"{n:06d}.npz" for n in (901, 902)]
    for path, ids in zip(paths, ([0, 1], [2, 3]), strict=True):
        np.savez(path, **compact_rows(ids))
    rows, sizes, total = benchmark.sample_rows(paths, (1, 3, 4), seed=17)
    assert total == 4
    assert sizes == (1, 3, 4)
    assert sorted(rows["public"][:, 0].tolist()) == [0, 1, 2, 3]
    assert np.array_equal(rows["public"][:, 0], rows["public"][:, 1])
    again, _, _ = benchmark.sample_rows(paths, (1, 3, 4), seed=17)
    np.testing.assert_array_equal(rows["public"], again["public"])


def test_legal_pipeline_only_reads_actor_cards_and_returns_probabilities():
    rows = compact_rows([1, 2])
    spec = Spec("logistic", "F2", "ce", 2, 3, 4)
    model = make_model(spec, np.ones((4, 2), np.float32)).eval()
    pipeline = benchmark.Pipeline(model, torch.device("cpu"))
    with torch.inference_mode():
        assert benchmark.validate_sample(pipeline, rows) == {
            "head_features": [2, 29], "predictions": [2, 3],
        }
        before = pipeline.predict(pipeline.prepare(rows))
        rows["cards"][:, 1] = 65000  # Private codes are never read by this path.
        rows["attack"][:] = np.nan  # Omitted attack block is also never read.
        after = pipeline.predict(pipeline.prepare(rows))
    assert before.shape == (2, 3)
    np.testing.assert_allclose(before, after)
    np.testing.assert_allclose(after.sum(axis=1), np.ones(2), atol=1e-6)


def test_cached_dynamic_forward_matches_uncached():
    rows = compact_rows([1, 2])
    rows["cards"][0, 0, :4] = [0, 1, 5, 9]  # Padding, artifact, unused, learned.
    rows["learned_public"][0, 0] = 9
    static = np.arange(8, dtype=np.float32).reshape(4, 2) * 0.1
    model = make_model(Spec("deep-sets", "F4", "mse", 2, 3, 4), static).eval()
    pipeline = benchmark.Pipeline(model, torch.device("cpu"))
    with torch.inference_mode():
        info = benchmark.cache_parity(pipeline, rows, (1, 2))
    assert info["table_bytes"] == 4 * 32 * 4
    assert max(info["max_abs_output_error_by_batch"].values()) < 1e-6


def test_model_cases_includes_validation_choices_and_representative_families():
    manifest = {
        "models": {"both": {}, "legal": {}, "deep-sets-F4-ce": {}, "unused": {}},
        "selected": {"all_legal": "legal", "all_privileged": "both", "ce_legal": "legal"},
    }
    assert benchmark.model_cases(manifest) == ("legal", "both", "deep-sets-F4-ce")


def test_verified_inputs_bind_frozen_manifest_and_shard_digests(tmp_path):
    paths = [tmp_path / "000901.npz"]
    paths[0].write_bytes(b"recorded projection")
    audit = tmp_path / "extraction-audit.json"
    audit.write_text(json.dumps({"batches": [{"update": 901, "sha256": hashlib.sha256(
        paths[0].read_bytes()).hexdigest()}]}))
    manifest = tmp_path / "model-manifest.json"
    manifest.write_bytes(b"{}")
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({
        "source_audit_sha256": hashlib.sha256(audit.read_bytes()).hexdigest(),
        "model_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }))
    assert benchmark.verify_inputs(paths, audit, manifest, selection)["verified_shards"] == 1
    paths[0].write_bytes(b"different observations")
    with pytest.raises(ValueError, match="shard"):
        benchmark.verify_inputs(paths, audit, manifest, selection)
