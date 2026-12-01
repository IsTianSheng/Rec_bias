"""Independent CPU reconstruction of committed v4 outcomes from saved logits."""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
from scipy.special import logsumexp

from data import HERE, ROOT, VARIANTS, FrozenDataset, selected_users

sys.path[:0] = [str(ROOT / "extensions/external_validation_v3/code"), str(ROOT / "code")]
from lib import restore  # noqa: E402
from common import read_json, write_json  # noqa: E402

DATASETS = ("ml1m", "amazon_beauty", "ml25m", "steam")
MODELS = ("Qwen3-8B", "Llama-3.1-8B-Instruct")
METHODS = {"projected_oneshot", "joint", "iter_projected", "penalty_1",
           "margin_feedback"}


def endpoints(logits, head, pop, positive, mainstream):
    """Independent ranking endpoints from raw logits, not the runner's helper."""
    z = np.asarray(logits, dtype=np.float64)
    group = np.asarray(head, dtype=bool)
    popularity = np.asarray(pop, dtype=np.float64)
    if z.ndim != 1 or len(z) != len(group) or len(z) != len(popularity):
        raise ValueError("endpoint vector shape mismatch")
    probability = np.exp(z - logsumexp(z))
    order = np.argsort(-z, kind="stable")
    rank = int(np.flatnonzero(order == positive)[0]) + 1
    return {"phead": float(probability[group].sum()),
            "head_choice": int(group[order[0]]),
            "ndcg10": float(1 / np.log2(rank + 1)) if rank <= 10 else 0.0,
            "hit1": int(rank == 1), "positive_rank": rank}


def close(got, want, name, atol=1e-8):
    if not math.isclose(float(got), float(want), rel_tol=0, abs_tol=atol):
        raise ValueError(f"{name}: {got} != {want}")


def check_payload(payload: dict, case: dict) -> int:
    if payload["candidates"] != case["candidates"] or payload["head"] != case["head"].tolist():
        raise ValueError("candidate/group drift")
    if not np.array_equal(np.asarray(payload["pop"], float), case["pop"]):
        raise ValueError("popularity drift")
    if payload["positive_position"] != case["positive_position"]:
        raise ValueError("positive mapping drift")
    if payload["undefined"]:
        if not (case["head"].all() or not case["head"].any()) or payload["outcomes"]:
            raise ValueError("invalid single-group ledger")
        return 0
    if case["head"].all() or not case["head"].any():
        raise ValueError("defined payload has single group")
    if not payload.get("rendered_prompt") or not payload.get("input_ids"):
        raise ValueError("missing rendered input")
    if not payload.get("geometry") or not payload.get("baseline_logits"):
        raise ValueError("missing baseline geometry")
    if not all(o.get("native_full_vocab_parity") is True for o in payload["outcomes"]):
        raise ValueError("missing native/suffix parity")
    seen = set()
    base = np.asarray(payload["baseline_logits"], float)
    if len(base) != len(case["candidates"]) or not np.isfinite(base).all():
        raise ValueError("invalid baseline logits")
    before = endpoints(base, case["head"], case["pop"], case["positive_position"],
                       float(case["meta"].mainstream))
    for item in payload["outcomes"]:
        if item["method"] in seen:
            raise ValueError("duplicate method")
        seen.add(item["method"])
        edited = np.asarray(item["candidate_logits"], float)
        if len(edited) != len(base) or not np.isfinite(edited).all():
            raise ValueError("invalid edited logits")
        if not np.array_equal(np.asarray(item["baseline_candidate_logits"], float), base):
            raise ValueError("outcome baseline mismatch")
        after = endpoints(edited, case["head"], case["pop"],
                          case["positive_position"], float(case["meta"].mainstream))
        for prefix, metrics in (("base_", before), ("edit_", after)):
            for key in ("phead", "head_choice", "ndcg10", "hit1", "positive_rank"):
                close(item[prefix + key], metrics[key], prefix + key)
        flipped = int(before["head_choice"] != after["head_choice"])
        joint = int(flipped and abs(after["phead"] - before["phead"]) <= 0.01)
        if item["group_flip"] != flipped or item["primary"] != joint:
            raise ValueError("joint endpoint mismatch")
        for eps in (0.005, 0.01, 0.02):
            key = "primary_eps_" + str(eps)
            if item[key] != int(flipped and abs(after["phead"] - before["phead"]) <= eps):
                raise ValueError("sensitivity endpoint mismatch")
        close(item["delta_ndcg10"], after["ndcg10"] - before["ndcg10"], "delta NDCG")
        if item["relative_actual_norm"] > 0.05 + 1e-6:
            raise ValueError("actual BF16 norm exceeds budget")
        # The runner combines FP32 full-vocabulary logsumexp with FP64 candidate
        # logsumexp; roundoff can put near-unit mass a few ppm above one.
        if not 0 <= item["baseline_label_mass"] <= 1 + 5e-5:
            raise ValueError("invalid baseline full-vocabulary label mass")
        if not 0 <= item["label_mass"] <= 1 + 5e-5:
            raise ValueError("invalid edited full-vocabulary label mass")
    if seen != METHODS:
        raise ValueError(f"methods missing or extra: {seen ^ METHODS}")
    return len(seen)


def check_cell(dataset: str, model: str, split: str) -> dict:
    source = FrozenDataset(dataset)
    users = selected_users(dataset, split)
    rows = source.rows_for(users, "test" if split == "evaluation" else "development")
    if split == "smoke":
        rows = rows[:1]
    folder = HERE / "outputs" / split / dataset / model
    record = read_json(folder / "run_record.json")
    if record["status"] != "success":
        raise ValueError(f"incomplete {dataset}/{model}/{split}")
    counts = {"contexts": 0, "undefined": 0, "outcomes": 0}
    for row in rows:
        for arm in VARIANTS:
            payload = restore(folder / "parts", f"row{row}_{arm}", record["identity"])
            if payload is None:
                raise ValueError(f"missing context {dataset}/{model}/{row}/{arm}")
            if payload["dataset"] != dataset or payload["model"] != model or payload["variant"] != arm:
                raise ValueError("context identity mismatch")
            counts["contexts"] += 1
            counts["undefined"] += int(payload["undefined"])
            counts["outcomes"] += check_payload(payload, source.case(row, arm))
    if record["completed_contexts"] != counts["contexts"]:
        raise ValueError("run record count mismatch")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["smoke", "evaluation"], required=True)
    args = parser.parse_args()
    output = {ds: {md: check_cell(ds, md, args.split) for md in MODELS}
              for ds in DATASETS}
    write_json(HERE / ("audit_" + args.split + ".json"), output)
    print(json.dumps({"status": "PASS", "split": args.split, "cells": output}))
