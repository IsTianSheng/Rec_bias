"""Pre-run input, leakage, comparison, and tokenizer audit; no model inference."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data import HERE, ROOT, VARIANTS, FrozenDataset, extension, prompt_path, selected_users

sys.path.insert(0, str(ROOT / "code"))
from common import model_dir, sha, write_json  # noqa: E402

DATASETS = ("ml1m", "amazon_beauty", "ml25m", "steam")
MODELS = ("Qwen3-8B", "Llama-3.1-8B-Instruct")


def audit() -> dict:
    result = {"datasets": {}, "models": {}, "files": {}, "status": "checked"}
    for ds in DATASETS:
        source = FrozenDataset(ds)
        smoke, evaluation = selected_users(ds, "smoke"), selected_users(ds, "evaluation")
        if set(smoke) & set(evaluation):
            raise ValueError(f"{ds}: development/evaluation user overlap")
        rows = source.rows_for(evaluation, "test")
        source.rows_for(smoke, "development")
        catalog_path = prompt_path(ds).parent / "popularity_train.parquet"
        catalog = pd.read_parquet(catalog_path, columns=["is_head20"])
        catalog_head_fraction = float(catalog.is_head20.mean())
        counts = {arm: {"rows": 0, "single_group": 0,
                        "positions": [0] * (10 if arm.startswith("k10") else 20),
                        "head_positions": 0} for arm in VARIANTS}
        for row in rows:
            original = source.prompts[row]
            if hashlib.sha256(original["prompt"].encode()).hexdigest() != original["prompt_sha256"]:
                raise ValueError(f"{ds}/{row}: original prompt SHA mismatch")
            ref = source.case(row, "k20_generation")
            if ref["positive_position"] != int(source.table.iloc[row].positive_position):
                raise ValueError(f"{ds}/{row}: positive position changed")
            if not np.array_equal(ref["head"], source.head[row]):
                raise ValueError(f"{ds}/{row}: K20 group changed")
            base_set = set(ref["candidates"])
            for arm in VARIANTS:
                case = source.case(row, arm)
                if len(case["candidates"]) != len(set(case["candidates"])):
                    raise ValueError(f"{ds}/{row}/{arm}: duplicate candidate")
                if not set(case["candidates"]) <= base_set:
                    raise ValueError(f"{ds}/{row}/{arm}: candidate not nested")
                if case["prompt"].split("\nCandidates:\n")[0] != ref["prompt"].split("\nCandidates:\n")[0]:
                    raise ValueError(f"{ds}/{row}/{arm}: history changed")
                if case["prompt"].split("\nTask:", 1)[1] != ref["prompt"].split("\nTask:", 1)[1]:
                    raise ValueError(f"{ds}/{row}/{arm}: task text changed")
                if len(case["candidates"]) != (10 if arm.startswith("k10") else 20):
                    raise ValueError(f"{ds}/{row}/{arm}: candidate count")
                counts[arm]["rows"] += 1
                counts[arm]["single_group"] += int(case["head"].all() or not case["head"].any())
                counts[arm]["positions"][case["positive_position"]] += 1
                counts[arm]["head_positions"] += int(case["head"].sum())
            if source.case(row, "k10_prefill")["candidates"] != source.case(row, "k10_generation")["candidates"]:
                raise ValueError("interface arm changed candidate set")
        for user in evaluation:
            user_rows = source.table.loc[source.table.typed_user == user].row.tolist()
            k10_sets = [set(source.case(int(i), "k10_prefill")["candidates"]) for i in user_rows]
            k20_sets = [set(source.case(int(i), "k20_generation")["candidates"]) for i in user_rows]
            if not all(x == k10_sets[0] for x in k10_sets) or not all(x == k20_sets[0] for x in k20_sets):
                raise ValueError(f"{ds}/{user}: candidate sets differ across permutations")
        files = [source.prepared / "rows.parquet", source.prepared / "metadata.npz",
                 prompt_path(ds), catalog_path, extension(ds) / "protocol/design.json"]
        result["files"].update({str(p): sha(p) for p in files})
        for arm, count in counts.items():
            count["candidate_head_fraction"] = count["head_positions"] / (
                count["rows"] * len(count["positions"]))
            count["head_overrepresentation_ratio"] = (count["candidate_head_fraction"] /
                                                        catalog_head_fraction)
        result["datasets"][ds] = {"evaluation_users": len(evaluation),
                                  "evaluation_prompts": len(rows), "smoke_users": len(smoke),
                                  "catalog_head_fraction": catalog_head_fraction,
                                  "arms": counts}
    from transformers import AutoTokenizer
    for model in MODELS:
        path = model_dir(model)
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                                  trust_remote_code=False)
        ids = [tokenizer.encode(chr(65 + i), add_special_tokens=False) for i in range(20)]
        if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != 20:
            raise ValueError(f"{model}: labels A--T are not distinct one-token labels")
        kwargs = {"enable_thinking": False} if model.startswith("Qwen") else {}
        for ds in DATASETS:
            source = FrozenDataset(ds)
            row = source.rows_for(selected_users(ds, "smoke"), "development")[0]
            for arm in VARIANTS:
                case = source.case(row, arm)
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": case["prompt"]}],
                    tokenize=False, add_generation_prompt=True, **kwargs
                ) + case["assistant_prefix"]
                tokens = tokenizer(rendered, add_special_tokens=False)["input_ids"]
                if not tokens or len(tokens) > 4096:
                    raise ValueError(f"{ds}/{model}/{arm}: invalid tokenized prompt")
                if case["assistant_prefix"] and not rendered.endswith("The best option is <"):
                    raise ValueError("assistant prefill missing")
                if not case["assistant_prefix"] and rendered.endswith("The best option is <"):
                    raise ValueError("generation-start accidentally includes assistant prefill")
        result["models"][model] = {"local_path": str(path), "label_token_ids": [x[0] for x in ids]}
    return result


if __name__ == "__main__":
    report = audit()
    write_json(HERE / "audit_inputs.json", report)
    write_json(HERE / "candidate_sampling_bias_report.json",
               {ds: {"catalog_head_fraction": value["catalog_head_fraction"],
                     "arms": {arm: {"candidate_head_fraction": record["candidate_head_fraction"],
                                    "head_overrepresentation_ratio": record["head_overrepresentation_ratio"],
                                    "positive_positions": record["positions"]}
                              for arm, record in value["arms"].items()}}
                for ds, value in report["datasets"].items()})
    print(json.dumps({"status": "PASS", "datasets": report["datasets"],
                      "models": list(report["models"])}, ensure_ascii=False))
