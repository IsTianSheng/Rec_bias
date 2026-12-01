"""Freeze the ML-25M cohort, capacity-matched predictors, and power calculation."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "external_validation_v3"
sys.path.insert(0, str(V3 / "code"))
from prepare import RAW, SEEDS, TEMPLATE
from lib import model_dir, sha, write_json

MODELS = ("Qwen3-8B", "Llama-3.1-8B-Instruct")
BASE = ["p0", "abs_margin", "nhead", "log_margin_cost", "initial_head"]
AUG = BASE + ["neg_log_eta"]
TARGET = .003
FAMILY = 4  # Two model families by two prespecified comparisons.


def features(g):
    return {**g, "log_margin_cost": np.log(max(g["margin_cost"], 1e-15)),
            "neg_log_eta": -np.log(max(g["eta"], 1e-12))}


def fit(model):
    directory = V3 / "outputs/calibration/ml25m" / model
    record = json.loads((directory / "run_record.json").read_text())
    assert record["status"] == "success"
    data = []
    for marker in sorted((directory / "parts").glob("*_head20.commit.json")):
        commit = json.loads(marker.read_text())
        source = marker.parent / (commit["key"] + ".data.json")
        assert commit["identity"] == record["identity"] and commit["complete"]
        assert sha(source) == commit["files"][source.name]
        payload = json.loads(source.read_text())
        endpoint, = [o for o in payload["outcomes"] if o["method"] == "joint" and o["budget"] == .05]
        if payload["geometry"]["strict_admitted"]:
            data.append({**features(payload["geometry"]), "strict": endpoint["strict"],
                         "typed_user": payload["typed_user"]})
    frame = pd.DataFrame(data)
    weights = 1 / frame.groupby("typed_user").typed_user.transform("size")
    models = {}
    for name, cols in (("base", BASE), ("aug", AUG)):
        estimator = HistGradientBoostingClassifier(
            max_iter=60, max_leaf_nodes=4, learning_rate=.05, min_samples_leaf=20,
            l2_regularization=1, early_stopping=False, random_state=401,
        )
        models[name] = estimator.fit(frame[cols], frame.strict, sample_weight=weights)
    joblib.dump(models, HERE / f"{model}.joblib")
    old_eval = pd.read_parquet(V3 / "outputs" / f"ml25m__{model}__held_predictions.parquet")
    assert set(frame.typed_user).isdisjoint(old_eval.typed_user)
    forecasts = {}
    for name, cols in (("base", BASE), ("aug", AUG)):
        forecasts[name] = models[name].predict_proba(old_eval[cols])[:, 1] * old_eval.strict_admitted
    gain = ((forecasts["base"] - old_eval.strict)**2
            - (forecasts["aug"] - old_eval.strict)**2)
    sd = gain.groupby(old_eval.typed_user).mean().std()
    # Fixed meaningful difference, with variance estimated only from old users.
    n = int(np.ceil(((norm.ppf(1 - .05 / (2 * FAMILY)) + norm.ppf(.80)) * sd / TARGET)**2))
    return {"fit_users": frame.typed_user.nunique(), "pilot_sd": float(sd), "required_users": n}


def cohort(n):
    data = V3 / "data/ml25m"
    items = pd.read_parquet(data / "popularity_train.parquet").set_index("item_id")
    catalog = sorted(items.index)
    val = pd.read_parquet(data / "val.parquet")
    test = pd.read_parquet(data / "test.parquet")
    core = set(pd.read_parquet(data / "train.parquet", columns=["user_id"]).user_id.unique())
    eligible = core & set(val.loc[val.item_id.isin(items.index), "user_id"]) & set(
        test.loc[test.item_id.isin(items.index), "user_id"])
    historical = json.loads((data / "historical_users.json").read_text())["users"]
    prior = json.loads((data / "cohorts.json").read_text())
    eligible -= set(historical) | {u for users in prior.values() for u in users}
    ordered = sorted(eligible, key=lambda u: hashlib.sha256(f"independent-k20-v7:{u}".encode()).digest())
    assert len(ordered) >= n + 8
    users = ordered[:n + 8]
    train = pd.read_parquet(data / "train.parquet", filters=[("user_id", "in", users)])
    val = val[val.user_id.isin(users)]
    test = test[test.user_id.isin(users)].set_index("user_id")
    history = pd.concat([train, val]).sort_values(["user_id", "timestamp", "raw_order"], kind="stable")
    histories = {user: group.item_id.tolist()[-10:]
                 for user, group in history.groupby("user_id", observed=True)}
    historical_logpop = train.assign(logpop=train.item_id.map(items.DatasetPop).astype(float))
    historical_logpop = historical_logpop.groupby("user_id", observed=True).logpop.mean()
    seen = {int(user): set() for user in users}
    with zipfile.ZipFile(RAW / "ml-25m.zip") as archive, archive.open("ml-25m/ratings.csv") as ratings:
        for chunk in pd.read_csv(ratings, usecols=["userId", "movieId"], chunksize=1_000_000):
            for row in chunk[chunk.userId.isin(seen)].itertuples(index=False):
                seen[row.userId].add(str(row.movieId))
    result = []
    for i, user in enumerate(users):
        target = test.loc[user, "item_id"]
        rng = np.random.default_rng(int(hashlib.sha256(("candidates-v3:ml25m:" + user).encode()).hexdigest()[:16], 16))
        excluded = seen[int(user)]
        assert target in excluded
        negative = []
        while len(negative) < 19:
            candidate = catalog[int(rng.integers(len(catalog)))]
            if candidate not in excluded:
                negative.append(candidate)
                excluded.add(candidate)
        base = [target] + negative
        past = histories[user]
        for perm, seed in enumerate(SEEDS):
            key = int(hashlib.sha256(("ml25m:" + user).encode()).hexdigest()[:8], 16)
            order = np.random.default_rng(np.random.SeedSequence([seed, key])).permutation(20)
            candidates = [base[j] for j in order]
            meta = items.loc[candidates]
            prompt = TEMPLATE.format(
                history="\n".join(f"{j+1}. {items.loc[c, 'title']}" for j, c in enumerate(past)),
                candidates="\n".join(f"<{chr(65+j)}>. {meta.loc[c, 'title']}" for j, c in enumerate(candidates)),
            )
            result.append(dict(row=len(result), user=user, permutation=perm, smoke=i < 8,
                               prompt=prompt, candidates=candidates, positive_position=candidates.index(target),
                               head=meta.is_head20.tolist(), pop=meta.DatasetPop.tolist(),
                               historical_logpop=float(historical_logpop.loc[user])))
    path = HERE / "cohort.jsonl"
    with path.open("w") as out:
        for row in result:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(eligible)


def main():
    if (HERE / "release.json").exists():
        raise SystemExit("Existing release is immutable.")
    fits = {model: fit(model) for model in MODELS}
    n = int(np.ceil(max(256, *(v["required_users"] for v in fits.values())) / .98))
    print(f"Power calculation: {fits}; target cohort {n}", flush=True)
    eligible = cohort(n)
    files = ["prepare_validation.py", "run_validation.py", "analyze_validation.py", "cohort.jsonl"]
    files += [f"{model}.joblib" for model in MODELS]
    engine = json.loads((V3 / "protocol/release.json").read_text())
    weights = {str(p): {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
               for model in MODELS for p in model_dir(model).iterdir() if p.is_file()}
    write_json(HERE / "release.json", {
        "evaluation_users": n, "smoke_users": 8, "eligible_unused_users": eligible,
        "brier_target": TARGET, "power": .80, "comparisons": FAMILY, "fits": fits,
        "engine_release_sha256": sha(V3 / "protocol/release.json"),
        "engine_sources": engine["sources"],
        "budget": .05, "trust_radius": .005, "updates": 10, "epsilon": .01, "strict_margin": .25,
        "files": {p: sha(HERE / p) for p in files},
        "model_files": weights,
    })
    print(f"Frozen {n} evaluation users and eight smoke users from {eligible} eligible users.")


if __name__ == "__main__":
    main()
