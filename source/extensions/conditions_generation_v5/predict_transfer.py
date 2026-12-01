"""No-refit K20->K10 transfer of frozen strict-event predictors."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V4 = ROOT / "extensions/interface_scale_v4"
sys.path[:0] = [str(V4), str(ROOT / "extensions/external_validation_v3/code")]
from data import FrozenDataset, extension, selected_users  # noqa: E402
from lib import read_json, restore, sha  # noqa: E402

DATASETS = ("ml1m", "amazon_beauty", "ml25m", "steam")
MODELS = ("Qwen3-8B", "Llama-3.1-8B-Instruct")
BASE = ("p0", "abs_margin", "nhead", "log_margin_cost", "initial_head")
AUG = BASE + ("neg_log_eta",)
B = 20_000
FAMILY_SIZE = 8


def one_context(source: FrozenDataset, dataset: str, model: str, row: int,
                arm: str) -> dict:
    user = str(source.table.iloc[row].typed_user)
    if arm == "k20_prefill":
        folder = extension(dataset) / "outputs/evaluation" / dataset / model
        site = 27 if model.startswith("Qwen") else 24
        key = f"row{row}_site{site}_head20"
        undefined = bool(source.head[row].all() or not source.head[row].any())
    else:
        folder = V4 / "outputs/evaluation" / dataset / model
        key = f"row{row}_k10_prefill"
        undefined = False
    record = read_json(folder / "run_record.json")
    assert record["status"] == "success"
    payload = restore(folder / "parts", key, record["identity"])
    if arm != "k20_prefill":
        assert payload is not None
        undefined = bool(payload["undefined"])
    if undefined:
        return {"dataset": dataset, "model": model, "arm": arm, "row": row,
                "typed_user": user, "undefined": 1, "weak_admitted": 0,
                "strict_admitted": 0, "primary": 0, "strict": 0}
    if payload is None:
        raise RuntimeError(f"missing defined checkpoint: {folder}/{key}")
    if payload["row"] != row or payload["dataset"] != dataset or payload["model"] != model:
        raise RuntimeError("checkpoint metadata mismatch")
    matches = [x for x in payload["outcomes"] if x["method"] == "joint"
               and abs(float(x["budget"]) - .05) < 1e-12]
    if len(matches) != 1:
        raise RuntimeError("expected one joint method at budget 0.05")
    item = matches[0]
    g = payload["geometry"]
    return {"dataset": dataset, "model": model, "arm": arm, "row": row,
            "typed_user": user, "undefined": 0,
            "weak_admitted": int(g["weak_admitted"]),
            "strict_admitted": int(g["strict_admitted"]),
            "primary": int(item["primary"]), "strict": int(item["strict"]),
            "p0": float(g["p0"]), "abs_margin": float(g["abs_margin"]),
            "nhead": int(g["nhead"]), "initial_head": int(g["initial_head"]),
            "log_margin_cost": float(np.log(max(float(g["margin_cost"]), 1e-15))),
            "neg_log_eta": float(-np.log(max(float(g["eta"]), 1e-12)))}


def predict(bundle: dict, name: str, frame: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(frame), dtype=float)
    valid = frame.strict_admitted.to_numpy(bool)
    if valid.any():
        model = bundle[name + "_model"]
        if model is None:
            out[valid] = float(bundle[name + "_constant"])
        else:
            cols = BASE if name == "base" else AUG
            out[valid] = model.predict_proba(frame.loc[valid, list(cols)].to_numpy(float))[:, 1]
    return out


def metrics(frame: pd.DataFrame) -> dict:
    y = frame.strict.to_numpy(int)
    w = 1 / frame.groupby("typed_user").typed_user.transform("size").to_numpy(float)
    out = {"contexts": len(frame), "users": frame.typed_user.nunique(),
           "undefined": int(frame.undefined.sum()), "strict_prevalence": float(np.average(y, weights=w)),
           "primary_rate": float(frame.groupby("typed_user").primary.mean().mean()),
           "weak_admitted_rate": float(frame.groupby("typed_user").weak_admitted.mean().mean()),
           "strict_admitted_rate": float(frame.groupby("typed_user").strict_admitted.mean().mean())}
    admitted = frame[frame.weak_admitted == 1]
    out["primary_given_weak_admitted"] = float(admitted.primary.mean()) if len(admitted) else None
    for name in ("base", "aug"):
        p = frame[name + "_probability"].to_numpy(float)
        out[name + "_brier"] = float(np.average((p - y) ** 2, weights=w))
        out[name + "_auc"] = float(roc_auc_score(y, p, sample_weight=w)) if len(np.unique(y)) > 1 else None
        out[name + "_ap"] = float(average_precision_score(y, p, sample_weight=w)) if y.sum() else None
        out[name + "_mean_probability"] = float(np.average(p, weights=w))
        gate = frame.strict_admitted.to_numpy(bool)
        out[name + "_gate_brier"] = float(np.average((p[gate] - y[gate]) ** 2, weights=w[gate])) if gate.any() else None
        out[name + "_gate_auc"] = (float(roc_auc_score(y[gate], p[gate], sample_weight=w[gate]))
                                    if gate.any() and len(np.unique(y[gate])) > 1 else None)
        out[name + "_gate_ap"] = (float(average_precision_score(y[gate], p[gate], sample_weight=w[gate]))
                                   if gate.any() and y[gate].sum() else None)
    out["always_failure_brier"] = out["strict_prevalence"]
    out["base_minus_aug_brier"] = out["base_brier"] - out["aug_brier"]
    return out


def paired_ci(user_values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pieces = []
    for start in range(0, B, 500):
        idx = rng.integers(0, len(user_values), size=(min(500, B - start), len(user_values)))
        pieces.append(user_values[idx].mean(axis=1))
    return tuple(float(x) for x in np.quantile(np.concatenate(pieces),
                                               [.05 / FAMILY_SIZE / 2,
                                                1 - .05 / FAMILY_SIZE / 2]))


def main() -> None:
    v4_manifest = read_json(V4 / "outputs/analysis/analysis_manifest.json")
    assert v4_manifest["status"] == "complete"
    rows = []
    bundle_paths = {}
    for dataset in DATASETS:
        source = FrozenDataset(dataset)
        users = selected_users(dataset, "evaluation")
        source_rows = source.rows_for(users, "test")
        assert len(users) == 128 and len(source_rows) == 384
        for model in MODELS:
            path = extension(dataset) / "outputs/calibration_models" / f"{dataset}__{model}.joblib"
            bundle_paths[f"{dataset}/{model}"] = path
            bundle = joblib.load(path)
            assert bundle["target"] == "joint strict at budget0.05"
            assert bundle["features"] == {"base": list(BASE), "augmented": list(AUG)}
            for row in source_rows:
                for arm in ("k20_prefill", "k10_prefill"):
                    rows.append(one_context(source, dataset, model, row, arm))
            subset = pd.DataFrame(rows)
            mask = (subset.dataset == dataset) & (subset.model == model)
            for name in ("base", "aug"):
                probabilities = predict(bundle, name, subset.loc[mask])
                for idx, p in zip(subset.index[mask], probabilities):
                    rows[idx][name + "_probability"] = float(p)
    frame = pd.DataFrame(rows)
    assert len(frame) == 4 * 2 * 2 * 384
    assert frame.groupby(["dataset", "model", "arm"]).typed_user.nunique().eq(128).all()
    output = HERE / "outputs/prediction_transfer"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output / "context_predictions.parquet", index=False)
    summaries = []
    contrasts = []
    paired = []
    calibration = []
    for dataset in DATASETS:
        for model in MODELS:
            cell = frame[(frame.dataset == dataset) & (frame.model == model)]
            for arm in ("k20_prefill", "k10_prefill"):
                part = cell[cell.arm == arm]
                summaries.append({"dataset": dataset, "model": model, "arm": arm, **metrics(part)})
                for name in ("base", "aug"):
                    # Zero probabilities from the exact gate form one bin;
                    # quantiles among admitted prompts preserve ties instead
                    # of arbitrarily splitting identical zero predictions.
                    zero = part[part.strict_admitted == 0]
                    if len(zero):
                        calibration.append({"dataset": dataset, "model": model,
                                            "arm": arm, "predictor": name,
                                            "bin": "gate_zero", "contexts": len(zero),
                                            "mean_prediction": 0.0,
                                            "observed_strict": float(zero.strict.mean())})
                    cut = part[part.strict_admitted == 1].copy()
                    if not len(cut):
                        continue
                    cut["bin"] = pd.qcut(cut[name + "_probability"], q=10,
                                          labels=False, duplicates="drop")
                    if cut["bin"].isna().all():
                        cut["bin"] = 0
                    for bin_id, group in cut.groupby("bin"):
                        calibration.append({"dataset": dataset, "model": model,
                                            "arm": arm, "predictor": name,
                                            "bin": f"admitted_{int(bin_id)}", "contexts": len(group),
                                            "mean_prediction": float(group[name + "_probability"].mean()),
                                            "observed_strict": float(group.strict.mean())})
            k20 = cell[cell.arm == "k20_prefill"].set_index("row")
            k10 = cell[cell.arm == "k10_prefill"].set_index("row")
            assert k20.index.equals(k10.index)
            shared = k20.index[(k20.weak_admitted == 1) & (k10.weak_admitted == 1)]
            paired.append({"dataset": dataset, "model": model,
                           "both_weak_admitted_contexts": len(shared),
                           "both_weak_admitted_users": k20.loc[shared].typed_user.nunique(),
                           "k20_primary_both_admitted": float(k20.loc[shared].primary.mean()) if len(shared) else None,
                           "k10_primary_both_admitted": float(k10.loc[shared].primary.mean()) if len(shared) else None,
                           "k20_admitted_k10_not": int(((k20.weak_admitted == 1) &
                                                        (k10.weak_admitted == 0)).sum()),
                           "k10_admitted_k20_not": int(((k10.weak_admitted == 1) &
                                                        (k20.weak_admitted == 0)).sum())})
            part = cell[cell.arm == "k10_prefill"].copy()
            part["gain"] = (part.base_probability - part.strict) ** 2 - (part.aug_probability - part.strict) ** 2
            user_gain = part.groupby("typed_user").gain.mean().to_numpy(float)
            lo, hi = paired_ci(user_gain, 20261106)
            contrasts.append({"dataset": dataset, "model": model,
                              "contrast": "K10 BASE minus AUG Brier",
                              "point": float(user_gain.mean()), "ci_lower": lo, "ci_upper": hi,
                              "users": len(user_gain), "draws": B,
                              "family_size": FAMILY_SIZE})
    pd.DataFrame(summaries).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output / "k10_brier_contrasts.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "paired_admission.csv", index=False)
    pd.DataFrame(calibration).to_csv(output / "calibration_bins.csv", index=False)
    manifest = {"status": "complete", "analysis_type": "post-review diagnostic; no refitting",
                "datasets": list(DATASETS), "models": list(MODELS),
                "selected_users_per_dataset": 128, "prompts_per_user": 3,
                "target": "joint strict at budget0.05", "bootstrap_draws": B,
                "family_size": FAMILY_SIZE,
                "source_hashes": {str(p.relative_to(ROOT)): sha(p) for p in
                                  [HERE / "PLAN.md", HERE / "predict_transfer.py",
                                   V4 / "release.json", V4 / "audit_evaluation.json",
                                   V4 / "outputs/analysis/analysis_manifest.json", *bundle_paths.values()]},
                "output_hashes": {p.name: sha(p) for p in output.iterdir()
                                  if p.is_file() and p.name != "manifest.json"}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("PASS: no-refit K20/K10 transfer on 3,072 paired prompts (6,144 arm-contexts); 8 corrected K10 Brier contrasts")


if __name__ == "__main__":
    main()
