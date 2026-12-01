"""Independent audit and user-level summary of v5 complete-answer continuations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V4 = ROOT / "extensions/interface_scale_v4"
sys.path[:0] = [str(HERE), str(V4), str(ROOT / "extensions/external_validation_v3/code")]
from answer_parser import parse  # noqa: E402
from data import FrozenDataset, selected_users  # noqa: E402
from generate_answers import ARMS, DATASETS, MODELS, MAX_NEW_TOKENS, check_release  # noqa: E402
from lib import read_json, restore, sha  # noqa: E402

B = 20_000


def decode_cell(dataset: str, model: str) -> list[dict]:
    source = FrozenDataset(dataset)
    rows = source.rows_for(selected_users(dataset, "evaluation"), "test")
    path = HERE / "outputs/evaluation" / dataset / model
    record = read_json(path / "run_record.json")
    if record["status"] != "success" or record["completed_contexts"] != 2 * len(rows):
        raise RuntimeError(f"incomplete generation cell: {dataset}/{model}")
    out = []
    for row in rows:
        for arm in ARMS:
            key = f"row{row}_{arm}"
            item = restore(path / "parts", key, record["identity"])
            if item is None:
                raise RuntimeError("missing verified generation commit: " + key)
            case = source.case(row, arm)
            assert item["dataset"] == dataset and item["model"] == model
            assert item["row"] == row and item["arm"] == arm
            assert item["typed_user"] == str(case["meta"].typed_user)
            assert item["head"] == case["head"].tolist()
            assert item["candidate_count"] == len(case["candidates"])
            base = {"dataset": dataset, "model": model, "row": row,
                    "typed_user": item["typed_user"], "arm": arm,
                    "undefined": int(item["undefined"])}
            if item["undefined"]:
                out.append({**base, "choice_valid_pair": 0, "choice_full_joint": 0,
                            "strict_valid_pair": 0, "strict_full_joint": 0,
                            "baseline_choice_valid": 0, "edited_choice_valid": 0,
                            "baseline_truncated": 0, "edited_truncated": 0,
                            "baseline_nonlabel_first_later_choice": 0,
                            "edited_nonlabel_first_later_choice": 0,
                            "v4_primary": 0, "v4_strict": 0,
                            "choice_parsed_group_flip": 0,
                            "conditional_and_choice_joint": 0,
                            "ambiguous_pair": 0})
                continue
            head = np.asarray(item["head"], dtype=bool)
            parsed = {}
            for phase in ("baseline", "edited"):
                answer = item[phase]
                result = parse(answer["text"], item["candidate_count"])
                for field in ("choice_label", "strict_label", "secondary_label",
                              "explicit_mentions", "ambiguous_explicit", "out_of_set_explicit"):
                    assert answer[field] == result[field], (key, phase, field)
                assert answer["new_tokens"] == len(answer["token_ids"])
                assert answer["new_tokens"] <= MAX_NEW_TOKENS
                assert answer["truncated"] == (not answer["terminated_eos"])
                if answer["token_ids"]:
                    assert answer["first_token_id"] == answer["token_ids"][0]
                assert not answer["first_top_is_label"]
                assert answer["max_candidate_logit_error"] <= .125 + 1e-12
                if phase == "edited":
                    assert answer["actual_delta_max_error"] <= .03125 + 1e-12
                parsed[phase] = result
            complete = not item["baseline"]["truncated"] and not item["edited"]["truncated"]
            labels = [parsed[k]["choice_label"] for k in ("baseline", "edited")]
            valid = complete and all(v is not None for v in labels)
            flip = bool(head[ord(labels[0]) - 65] != head[ord(labels[1]) - 65]) if valid else False
            stable = float(item["v4_abs_delta_phead"]) <= .01
            full_joint = int(valid and flip and stable)
            assert item["complete_pair"] == complete
            assert item["choice_valid_pair"] == valid
            assert item["choice_parsed_group_flip"] == flip
            assert item["choice_full_joint"] == full_joint
            strict = complete and all(parsed[k]["strict_label"] is not None for k in ("baseline", "edited"))
            assert item["strict_valid_pair"] == strict
            record_out = {**base, "choice_valid_pair": int(valid),
                          "choice_full_joint": full_joint,
                          "strict_valid_pair": int(strict),
                          "strict_full_joint": int(item["strict_full_joint"]),
                          "choice_parsed_group_flip": int(flip),
                          "conditional_and_choice_joint": int(item["v4_primary"] and full_joint),
                          "v4_primary": int(item["v4_primary"]),
                          "v4_strict": int(item["v4_strict"]),
                          "ambiguous_pair": int(any(parsed[k]["ambiguous_explicit"] for k in parsed))}
            for phase in ("baseline", "edited"):
                answer = item[phase]
                label = parsed[phase]["choice_label"]
                record_out[phase + "_choice_valid"] = int(label is not None and not answer["truncated"])
                record_out[phase + "_truncated"] = int(answer["truncated"])
                record_out[phase + "_nonlabel_first_later_choice"] = int(
                    not answer["first_top_is_label"] and label is not None and not answer["truncated"])
                record_out[phase + "_new_tokens"] = answer["new_tokens"]
                record_out[phase + "_label"] = label
            out.append(record_out)
    return out


def bootstrap_user_difference(frame: pd.DataFrame, column: str, seed: int) -> dict:
    pivot = frame.pivot_table(index="typed_user", columns="arm", values=column,
                              aggfunc="mean")
    assert len(pivot) == 128 and not pivot.isna().any().any()
    diff = (pivot["k10_generation"] - pivot["k20_generation"]).to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, B, 500):
        idx = rng.integers(0, len(diff), size=(min(500, B - start), len(diff)))
        draws.append(diff[idx].mean(axis=1))
    lo, hi = np.quantile(np.concatenate(draws), [.05 / 8 / 2, 1 - .05 / 8 / 2])
    return {"point": float(diff.mean()), "ci_lower": float(lo), "ci_upper": float(hi),
            "users": len(diff), "draws": B, "family_size": 8}


def main() -> None:
    release_hash = check_release()
    records = [r for dataset in DATASETS for model in MODELS
               for r in decode_cell(dataset, model)]
    frame = pd.DataFrame(records)
    assert len(frame) == 4 * 2 * 2 * 384
    output = HERE / "outputs/analysis"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output / "audited_answers.parquet", index=False)
    cols = ["choice_valid_pair", "choice_full_joint", "strict_valid_pair",
            "strict_full_joint", "baseline_choice_valid", "edited_choice_valid",
            "baseline_truncated", "edited_truncated",
            "baseline_nonlabel_first_later_choice",
            "edited_nonlabel_first_later_choice", "v4_primary", "v4_strict",
            "choice_parsed_group_flip", "conditional_and_choice_joint",
            "ambiguous_pair"]
    summaries = []
    contrasts = []
    for (dataset, model, arm), cell in frame.groupby(["dataset", "model", "arm"], sort=True):
        summary = {"dataset": dataset, "model": model, "arm": arm,
                   "contexts": len(cell), "users": cell.typed_user.nunique(),
                   "undefined": int(cell.undefined.sum())}
        for col in cols:
            summary[col + "_rate"] = float(cell.groupby("typed_user")[col].mean().mean())
        defined = cell[cell.undefined == 0]
        summary["full_joint_given_conditional_joint"] = (
            float(defined.loc[defined.v4_primary == 1, "choice_full_joint"].mean())
            if (defined.v4_primary == 1).any() else None)
        summary["mean_baseline_tokens"] = float(defined.baseline_new_tokens.mean())
        summary["mean_edited_tokens"] = float(defined.edited_new_tokens.mean())
        summaries.append(summary)
    for dataset in DATASETS:
        for model in MODELS:
            cell = frame[(frame.dataset == dataset) & (frame.model == model)]
            contrasts.append({"dataset": dataset, "model": model,
                              "contrast": "K10-K20 parsed full joint",
                              **bootstrap_user_difference(cell, "choice_full_joint", 20261106)})
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output / "paired_scale_contrasts.csv", index=False)
    manifest = {"status": "complete", "release_sha256": release_hash,
                "contexts_audited": len(frame), "undefined": int(frame.undefined.sum()),
                "max_new_tokens": MAX_NEW_TOKENS, "bootstrap_draws": B,
                "source_hashes": {str(p.relative_to(ROOT)): sha(p) for p in
                                  [HERE / "answer_parser.py", HERE / "generate_answers.py",
                                   HERE / "analyze_answers.py", HERE / "PLAN.md"]},
                "output_hashes": {p.name: sha(p) for p in output.iterdir()
                                  if p.is_file() and p.name != "manifest.json"}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PASS: audited {len(frame)} full-answer contexts and summarized 16 cells")


if __name__ == "__main__":
    main()
