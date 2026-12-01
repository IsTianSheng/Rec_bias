"""Paired, user-clustered v4 analysis against the frozen K20/prefill reference."""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from data import HERE, ROOT, VARIANTS, FrozenDataset, extension, selected_users
from audit_results import DATASETS, MODELS, METHODS, check_cell, endpoints, close

sys.path[:0] = [str(ROOT / "extensions/external_validation_v3/code"), str(ROOT / "code")]
from lib import restore  # noqa: E402
from common import read_json, write_json  # noqa: E402

REFERENCE = "k20_prefill"
ARMS = (REFERENCE,) + VARIANTS
BOOTSTRAP_DRAWS = 10000
BONFERRONI_ALPHA = 0.05 / (len(VARIANTS) * len(MODELS))


def outcome(payload, method):
    found = [x for x in payload["outcomes"] if x["method"] == method
             and math.isclose(float(x["budget"]), 0.05, abs_tol=1e-12)]
    if len(found) != 1:
        raise ValueError(f"expected exactly one budget-0.05 {method} outcome")
    return found[0]


def bootstrap_user_difference(frame: pd.DataFrame, seed: int) -> dict:
    users = frame.groupby("typed_user", sort=True).difference.mean().to_numpy(float)
    if len(users) != 128 or not np.isfinite(users).all():
        raise ValueError("paired analysis requires 128 finite user means")
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_DRAWS)
    for start in range(0, BOOTSTRAP_DRAWS, 128):
        count = min(128, BOOTSTRAP_DRAWS - start)
        indices = rng.integers(0, len(users), size=(count, len(users)))
        draws[start:start+count] = users[indices].mean(axis=1)
    return {"point": float(users.mean()),
            "ci_lower": float(np.quantile(draws, BONFERRONI_ALPHA / 2)),
            "ci_upper": float(np.quantile(draws, 1 - BONFERRONI_ALPHA / 2)),
            "n_users": len(users), "B": BOOTSTRAP_DRAWS,
            "alpha_family": 0.05, "family_size": 6}


def collect_cell(dataset: str, model: str) -> pd.DataFrame:
    check_cell(dataset, model, "evaluation")
    source = FrozenDataset(dataset)
    users = selected_users(dataset, "evaluation")
    rows = source.rows_for(users, "test")
    folder = HERE / "outputs/evaluation" / dataset / model
    record = read_json(folder / "run_record.json")
    old = extension(dataset) / "outputs/evaluation" / dataset / model
    old_record = read_json(old / "run_record.json")
    site = 27 if model.startswith("Qwen") else 24
    all_rows = []
    for row in rows:
        user = str(source.table.iloc[row].typed_user)
        for arm in ARMS:
            if arm == REFERENCE:
                key = f"row{row}_site{site}_head20"
                payload = restore(old / "parts", key, old_record["identity"])
                undefined = bool(source.head[row].all() or not source.head[row].any())
                if not undefined and payload is None:
                    raise ValueError("missing frozen K20 reference: " + key)
            else:
                payload = restore(folder / "parts", f"row{row}_{arm}", record["identity"])
                undefined = bool(payload["undefined"])
            for method in METHODS:
                item = None if undefined else outcome(payload, method)
                if item is not None and arm == REFERENCE:
                    base = np.asarray(payload["baseline_logits"], float)
                    edited = np.asarray(item["candidate_logits"], float)
                    before = endpoints(base, source.head[row], source.pop[row],
                                       int(source.table.iloc[row].positive_position),
                                       float(source.table.iloc[row].mainstream))
                    after = endpoints(edited, source.head[row], source.pop[row],
                                      int(source.table.iloc[row].positive_position),
                                      float(source.table.iloc[row].mainstream))
                    event = int(before["head_choice"] != after["head_choice"] and
                                abs(before["phead"] - after["phead"]) <= 0.01)
                    if item["primary"] != event:
                        raise ValueError("frozen reference primary event mismatch")
                    close(item["delta_ndcg10"], after["ndcg10"] - before["ndcg10"],
                          "frozen reference NDCG")
                all_rows.append({"dataset": dataset, "model": model, "row": row,
                                 "typed_user": user, "variant": arm, "method": method,
                                 "undefined": int(undefined),
                                 "weak_admitted": 0 if undefined else int(payload["geometry"]["weak_admitted"]),
                                 "primary": 0 if undefined else int(item["primary"]),
                                 "natural_joint": 0 if undefined else int(item["primary"] and
                                                                         item["unrestricted_top_is_label"]),
                                 "group_flip": 0 if undefined else int(item["group_flip"]),
                                 "delta_ndcg10": np.nan if undefined else float(item["delta_ndcg10"]),
                                 "baseline_label_mass": np.nan if undefined else float(item["baseline_label_mass"]),
                                 "edited_label_mass": np.nan if undefined else float(item["label_mass"]),
                                 "edited_top_is_label": np.nan if undefined else int(item["unrestricted_top_is_label"]),
                                 "phead_change_abs": np.nan if undefined else abs(float(item["delta_phead"]))})
    frame = pd.DataFrame(all_rows)
    if len(frame) != len(rows) * len(ARMS) * len(METHODS):
        raise ValueError("incomplete method grid")
    return frame


def analyze() -> dict:
    frames = [collect_cell(ds, model) for ds in DATASETS for model in MODELS]
    df = pd.concat(frames, ignore_index=True)
    output = HERE / "outputs/analysis"
    output.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output / "all_outcomes.parquet", index=False)
    summary = df.groupby(["dataset", "model", "variant", "method"], sort=True).agg(
        n_rows=("primary", "size"), n_users=("typed_user", "nunique"),
        undefined=("undefined", "sum"),
        structurally_admitted_rate=("weak_admitted", "mean"),
        joint_rate=("primary", "mean"),
        natural_joint_rate=("natural_joint", "mean"),
        group_flip_rate=("group_flip", "mean"),
        mean_delta_ndcg10=("delta_ndcg10", "mean"),
        baseline_label_mass=("baseline_label_mass", "mean"),
        edited_top_is_label=("edited_top_is_label", "mean"),
        mean_abs_phead_change=("phead_change_abs", "mean")).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    contrasts = []
    for ds in DATASETS:
        for model in MODELS:
            ref = df.loc[(df.dataset == ds) & (df.model == model) &
                         (df.variant == REFERENCE) & (df.method == "joint"),
                         ["row", "typed_user", "primary"]]
            for arm_index, arm in enumerate(VARIANTS):
                treatment = df.loc[(df.dataset == ds) & (df.model == model) &
                                   (df.variant == arm) & (df.method == "joint"),
                                   ["row", "typed_user", "primary"]]
                paired = treatment.merge(ref, on=["row", "typed_user"],
                                         suffixes=("_arm", "_ref"), validate="one_to_one")
                if len(paired) != 384:
                    raise ValueError("incomplete paired reference contrast")
                paired["difference"] = paired.primary_arm - paired.primary_ref
                ci = bootstrap_user_difference(paired, 20240617 + arm_index)
                contrasts.append({"dataset": ds, "model": model, "arm": arm, **ci})
    pd.DataFrame(contrasts).to_csv(output / "paired_joint_contrasts.csv", index=False)
    report = {"status": "complete", "cells": len(frames), "rows": len(df),
              "bootstrap_draws": BOOTSTRAP_DRAWS, "family_alpha": 0.05,
              "family_size_per_dataset": 6,
              "summary_csv": str(output / "summary.csv"),
              "paired_contrasts_csv": str(output / "paired_joint_contrasts.csv")}
    write_json(output / "analysis_manifest.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(analyze()))
