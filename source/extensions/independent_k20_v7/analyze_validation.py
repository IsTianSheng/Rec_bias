"""Evaluate frozen predictions and paired controllers on the unused ML-25M users."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import average_precision_score, roc_auc_score

from prepare_validation import AUG, BASE, HERE, MODELS, features, sha
from lib import read_json, restore, write_json


def interval(delta, family):
    delta = np.asarray(delta)
    rng = np.random.default_rng(401)
    samples = np.concatenate([
        delta[rng.integers(0, len(delta), (250, len(delta)))].mean(axis=1)
        for _ in range(200)
    ])
    alpha = .05 / (2 * family)
    return {"mean": float(delta.mean()), "ci": np.quantile(samples, [alpha, 1-alpha]).tolist()}


def metrics(frame, probability):
    y = frame.joint_strict
    weights = 1 / frame.groupby("user").user.transform("size")
    return {"brier": float(np.average((probability-y)**2, weights=weights)),
            "auc": float(roc_auc_score(y, probability, sample_weight=weights)),
            "ap": float(average_precision_score(y, probability, sample_weight=weights)),
            "observed": float(np.average(y, weights=weights)),
            "mean_forecast": float(np.average(probability, weights=weights))}


def main():
    release = read_json(HERE / "release.json")
    for file, expected in release["files"].items():
        assert sha(HERE / file) == expected
    cohort = [json.loads(line) for line in (HERE / "cohort.jsonl").read_text().splitlines()]
    reports, frames = {}, []
    for model in MODELS:
        folder = HERE / "outputs/evaluation" / model
        summary = read_json(folder / "summary.json")
        assert summary["release"] == sha(HERE / "release.json")
        records = []
        for row in cohort:
            if row["smoke"]:
                continue
            item = restore(folder / "parts", f"row{row['row']}", summary["identity"])
            assert item["row"] == row["row"] and item["user"] == row["user"]
            if not item["defined"]:
                assert len(set(row["head"])) == 1
                continue
            head = np.asarray(row["head"], bool)
            initial = np.asarray(item["base_logits"])
            p0 = softmax(initial)[head].sum()
            sign = 1 if head[initial.argmax()] else -1
            record = {**features(item["geometry"]), "model": model,
                      "user": item["user"], "row": item["row"]}
            for policy, result in item["policies"].items():
                logits = np.asarray(result["logits"])
                stable = abs(softmax(logits)[head].sum() - p0) <= release["epsilon"]
                flip = head[logits.argmax()] != head[initial.argmax()]
                margin = logits[head].max() - logits[~head].max()
                assert bool(stable and flip) == result["primary"]
                assert bool(stable and flip and sign * margin <= -release["strict_margin"]) == result["strict"]
                for field in ("primary", "strict", "suffix_calls", "backward_calls", "seconds", "actual_norm"):
                    record[f"{policy}_{field}"] = result[field]
                for field in ("ndcg10", "hit1", "recall10"):
                    record[f"baseline_{field}"] = item["baseline"][field]
                    record[f"{policy}_{field}"] = result["utility"][field]
            records.append(record)
        frame = pd.DataFrame(records)
        assert len(frame) == summary["defined"]
        models = joblib.load(HERE / f"{model}.joblib")
        gate = frame.strict_admitted
        report = {}
        for name, cols in (("base", BASE), ("aug", AUG)):
            probability = models[name].predict_proba(frame[cols])[:, 1] * gate
            frame[name] = probability
            report[name] = {"all": metrics(frame, probability),
                            "gate": metrics(frame[gate], probability[gate])}
        frame["brier_gain"] = (frame.base-frame.joint_strict)**2 - (frame.aug-frame.joint_strict)**2
        frame["band_gain"] = frame.band_primary.astype(float) - frame.joint_primary.astype(float)
        users = frame.groupby("user").mean(numeric_only=True)
        report["users"] = len(users)
        report["prompts"] = len(frame)
        report["brier_gain"] = interval(users.brier_gain, release["comparisons"])
        report["band_gain"] = interval(users.band_gain, release["comparisons"])
        report["policy_metrics"] = users.filter(regex="^(joint|band|baseline)_").mean().to_dict()
        reports[model] = report
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_parquet(HERE / "validation_predictions.parquet", index=False)
    write_json(HERE / "validation_results.json", reports)


if __name__ == "__main__":
    main()
