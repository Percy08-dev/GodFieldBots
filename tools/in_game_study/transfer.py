"""Frozen D1 to D2/D3 transfer on four prespecified mixed-opponent updates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tools.in_game_study import eval as evaluation
from tools.in_game_study import fitting, study
from tools.initial_hand_study import study as prior
from tools.initial_hand_study.card_matrix import load_catalog, make_static
from tools.initial_hand_study.matrix_study import ARCHIVE_SHA256


def frozen_fit(name, record, directory, static):
    file = directory / record["file"]
    if study.sha(file) != record["sha256"] or file.stat().st_size != record["size_bytes"]:
        raise ValueError(f"checkpoint {name} does not match the sealed manifest")
    spec = fitting.Spec(**record["spec"])
    model = fitting.make_model(spec, static)
    model.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
    return SimpleNamespace(spec=spec, model=model.eval())


def evaluate_transfer(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    primary = json.loads((args.primary / "value-study.json").read_text())
    selection = json.loads((args.primary / "selection.json").read_text())
    manifest_path = args.primary / "model-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (primary["source"]["pilot"] or primary["selection"] != selection
            or selection["model_manifest_sha256"] != study.sha(manifest_path)
            or study.sha(args.games) != ARCHIVE_SHA256 or manifest["selected"] != selection["selected"]):
        raise ValueError("completed D1 results, selection and model manifest do not agree")
    rows, audit, audit_sha, reconciled = study.load_rows(args.input, pilot=False, transfer=True)
    games = prior.read_games(args.games)
    test_games = prior.fixed_split(games)[2]
    keep = np.isin(games.dataset, ("D2", "D3")) & np.isin(games.update, study.TRANSFER_UPDATES)
    expected = np.intersect1d(np.flatnonzero(keep), test_games)
    np.testing.assert_array_equal(np.sort(reconciled), expected, err_msg="four-update D2/D3 population")
    g = rows["game"]
    if not np.isin(g, expected).all():
        raise ValueError("transfer row outside the four prespecified D2/D3 updates")
    np.testing.assert_array_equal(rows["actor"], games.learner[g], err_msg="transfer learning actors")
    np.testing.assert_array_equal(rows["reward"], games.reward[g], err_msg="learning actor reward")
    table = make_static(load_catalog(args.catalog))
    if (tuple(audit["catalog_ids"]) != table.ids
            or tuple(audit["public_columns"]) != tuple(primary["source"]["public_columns"])):
        raise ValueError("transfer feature dictionary differs from frozen D1")
    family = selection["selected"]["ce_legal"].split("-F", 1)[0]
    names = tuple(study.variant_name(family, f, "ce") for f in ("F2a", "F4"))
    if names != tuple(primary["feature_comparison_models"][f] for f in ("F2a", "F4")):
        raise ValueError("primary report comparison family disagrees with the sealed selection")
    fits = [frozen_fit(name, manifest["models"][name], args.primary, table.values) for name in names]
    if (fits[0].spec.family != fits[1].spec.family or tuple(fit.spec.feature for fit in fits) != ("F2a", "F4")
            or any(fit.spec.objective != "ce" for fit in fits)):
        raise ValueError("transfer requires one matched D1 Validation-selected probability-model family")
    world = fitting.DeviceRows(rows, "cpu")
    idx = np.arange(len(g))
    p = {name: fitting.forecast(fit, world, idx, args.batch_size) for name, fit in zip(names, fits, strict=True)}
    pred = {key: evaluation.value(proba) for key, proba in p.items()}
    pred["critic"] = rows["critic"]
    report = {}
    for dataset in ("D2", "D3"):
        mask = games.dataset[g] == dataset
        reward, game = rows["reward"][mask], g[mask]
        metrics = {name: evaluation.reward_metrics(reward, value[mask], game) for name, value in pred.items()}
        for name in names:
            metrics[name].update(evaluation.probability_metrics(reward, p[name][mask], detailed=False))
        pairs = {}
        for new, ref in ((names[1], names[0]), (names[0], "critic"), (names[1], "critic")):
            pairs[f"{new}_minus_{ref}"] = evaluation.paired_values(
                reward, pred[new][mask], pred[ref][mask], games.group[game], games.generation[game],
                bootstrap=args.bootstrap, seed=args.seed)
        report[dataset] = {"metrics": metrics, "paired_by_seed": pairs,
                           "roles": {role: int((games.role[game] == role).sum())
                                     for role in np.unique(games.role[game])}}
    prior.write_json(args.input / "transfer-study.json", {
        "design": "Frozen D1 Validation-selected CE family, learner actors only; descriptive D2/D3 transfer",
        "device": "cpu",
        "updates": study.TRANSFER_UPDATES, "primary_manifest_sha256": study.sha(manifest_path),
        "primary_selection_sha256": study.sha(args.primary / "selection.json"),
        "extraction_audit_sha256": audit_sha, "models": names, "cases": report,
    })
    print({k: {model: (v["n_decisions"], v["reward_mse"]) for model, v in row["metrics"].items()}
           for k, row in report.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=study.RUN / "auxiliary")
    parser.add_argument("--primary", type=Path, default=study.RUN)
    parser.add_argument("--catalog", type=Path, default=study.CATALOG)
    parser.add_argument("--games", type=Path, default=study.GAMES)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=17)
    evaluate_transfer(parser.parse_args())


if __name__ == "__main__":
    main()
