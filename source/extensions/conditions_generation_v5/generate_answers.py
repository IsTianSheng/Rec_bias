"""Checkpointed full-answer replay of frozen v4 generation-start edits."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V4 = ROOT / "extensions/interface_scale_v4"
sys.path[:0] = [str(V4), str(ROOT / "extensions/external_validation_v3/code"),
                str(ROOT / "code")]
from answer_parser import parse, test as parser_test  # noqa: E402
from data import FrozenDataset, selected_users  # noqa: E402
from lib import checkpoint, digest, model_dir, now, read_json, restore, sha, write_json  # noqa: E402
from live import edit_hook  # noqa: E402
from run_context import validate_release as validate_v4_release  # noqa: E402

DATASETS = ("ml1m", "amazon_beauty", "ml25m", "steam")
MODELS = ("Qwen3-8B", "Llama-3.1-8B-Instruct")
ARMS = ("k20_generation", "k10_generation")
MAX_NEW_TOKENS = 256
MIN_FREE_BYTES = 24 * 1024**3
LOGIT_TOLERANCE = 0.125
DELTA_TOLERANCE = 0.03125
RELEASE = HERE / "generation_release.json"


def source_hashes() -> dict:
    return {str(p.relative_to(ROOT)): sha(p) for p in
            [HERE / "PLAN.md", HERE / "answer_parser.py", HERE / "generate_answers.py",
             V4 / "release.json", V4 / "audit_evaluation.json"]}


def check_release() -> str:
    release = read_json(RELEASE)
    if release["source_hashes"] != source_hashes():
        raise RuntimeError("generation release source drift")
    if release["v4_release_sha256"] != validate_v4_release():
        raise RuntimeError("v4 source/input/model release drift")
    assert release["arms"] == list(ARMS) and release["max_new_tokens"] == MAX_NEW_TOKENS
    return sha(RELEASE)


def freeze() -> None:
    parser_test()
    if RELEASE.exists():
        check_release()
        print("PASS: existing generation release verified")
        return
    v4_hash = validate_v4_release()
    for dataset in DATASETS:
        for model in MODELS:
            path = HERE / "outputs/smoke" / dataset / model / "run_record.json"
            if not path.exists() or read_json(path).get("status") != "success":
                raise RuntimeError("all eight GPU smoke cells must pass before release")
    write_json(RELEASE, {"created_utc": now(), "source_hashes": source_hashes(),
                         "v4_release_sha256": v4_hash, "arms": list(ARMS),
                         "max_new_tokens": MAX_NEW_TOKENS,
                         "decoding": "greedy, prefill-only edit, cached continuation",
                         "parsers": "frozen answer_parser.py strict and secondary"})
    print("PASS: generation evaluation release frozen")


def eos_ids(tokenizer, model) -> set[int]:
    vals = [tokenizer.eos_token_id, model.generation_config.eos_token_id]
    result = set()
    for value in vals:
        if value is None:
            continue
        for token in (value if isinstance(value, (list, tuple)) else [value]):
            result.add(int(token))
    return result


def first_forward(model, ids: list[int], module, delta: np.ndarray | None,
                  cache: bool, label_ids: list[int]) -> tuple[object, dict]:
    import torch
    # Frozen v4 evaluated four identical prompt replicas and wrote the edit
    # into the first three. BF16 kernels can differ at batch size one.
    enc = torch.tensor([ids] * 4, dtype=torch.long, device="cuda:0")
    attention = torch.ones_like(enc)
    if delta is None:
        with torch.no_grad():
            out = model(input_ids=enc, attention_mask=attention,
                        use_cache=cache, logits_to_keep=1)
        actual = None
    else:
        write = np.zeros((4, len(delta)), dtype=np.float32)
        write[:3] = delta
        with torch.no_grad(), edit_hook(module, write, store={}) as store:
            out = model(input_ids=enc, attention_mask=attention,
                        use_cache=cache, logits_to_keep=1)
        actual = store["actual_delta"][0].cpu().numpy().astype(float)
    full = out.logits[0, -1].float()
    label = full[label_ids].cpu().numpy().astype(float)
    return out, {"top_token_id": int(full.argmax()),
                 "candidate_argmax": int(np.argmax(label)),
                 "candidate_logits": label, "actual_delta": actual}


def continuation(model, tokenizer, first, first_info: dict, ids: list[int],
                 stop_ids: set[int]) -> dict:
    import torch
    generated = []
    past = first.past_key_values
    past.batch_select_indices(torch.tensor([0], dtype=torch.long, device="cuda:0"))
    logits = first.logits[0, -1].float()
    terminated = False
    for step in range(MAX_NEW_TOKENS):
        token = int(logits.argmax())
        if token in stop_ids:
            terminated = True
            break
        generated.append(token)
        if step + 1 == MAX_NEW_TOKENS:
            break
        nxt = torch.tensor([[token]], dtype=torch.long, device="cuda:0")
        attention = torch.ones((1, len(ids) + len(generated)),
                               dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            out = model(input_ids=nxt, attention_mask=attention,
                        past_key_values=past, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        logits = out.logits[0, -1].float()
    text = tokenizer.decode(generated, skip_special_tokens=True,
                            clean_up_tokenization_spaces=False)
    return {"token_ids": generated, "text": text,
            "terminated_eos": terminated, "truncated": not terminated,
            "new_tokens": len(generated),
            "first_token_id": first_info["top_token_id"]}


def frozen_context(dataset: str, model: str, row: int, arm: str) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    folder = V4 / "outputs/evaluation" / dataset / model
    run = read_json(folder / "run_record.json")
    assert run["status"] == "success"
    key = f"row{row}_{arm}"
    payload = restore(folder / "parts", key, run["identity"])
    if payload is None:
        raise RuntimeError("missing audited v4 checkpoint: " + key)
    if payload["undefined"]:
        return payload, {}, np.empty(0), np.empty(0)
    joint = [item for item in payload["outcomes"] if item["method"] == "joint"
             and abs(float(item["budget"]) - .05) < 1e-12]
    if len(joint) != 1:
        raise RuntimeError("missing unique joint outcome")
    item = joint[0]
    with np.load(folder / "parts" / (key + ".npz"), allow_pickle=False) as arrays:
        request = arrays["requests"][item["vector_index"]].astype(np.float32)
        actual = arrays["actual_deltas"][item["vector_index"]].astype(float)
    return payload, item, request, actual


def execute_case(model, tokenizer, source: FrozenDataset, dataset: str,
                 model_name: str, row: int, arm: str,
                 label_token_ids: list[int], smoke: bool) -> dict:
    case = source.case(row, arm)
    payload, item, request, expected_actual = frozen_context(dataset, model_name, row, arm)
    base = {"dataset": dataset, "model": model_name, "row": row,
            "typed_user": str(case["meta"].typed_user), "arm": arm,
            "candidate_count": len(case["candidates"]),
            "head": case["head"].tolist(), "undefined": bool(payload["undefined"]),
            "v4_checkpoint_sha256": sha(V4 / "outputs/evaluation" / dataset / model_name /
                                        "parts" / f"row{row}_{arm}.commit.json")}
    if payload["undefined"]:
        return base
    assert hashlib.sha256(case["prompt"].encode()).hexdigest() == payload["prompt_sha256"]
    assert case["head"].tolist() == payload["head"]
    assert case["candidates"] == payload["candidates"]
    ids = payload["input_ids"]
    site = int(payload["site"])
    assert site == (27 if model_name.startswith("Qwen") else 24)
    module = model.model.layers[site - 1]
    tids = label_token_ids[:len(case["candidates"])]
    stop = eos_ids(tokenizer, model)
    records = {}
    for name, delta, saved in (("baseline", None, payload["baseline_logits"]),
                               ("edited", request, item["candidate_logits"])):
        first, info = first_forward(model, ids, module, delta, True, tids)
        max_error = float(np.max(np.abs(info["candidate_logits"] - np.asarray(saved, float))))
        if max_error > LOGIT_TOLERANCE:
            raise RuntimeError(f"cached first-step candidate logit drift {max_error:.4g}")
        if info["candidate_argmax"] != int(np.argmax(saved)):
            raise RuntimeError("cached first-step candidate winner drift")
        top_is_label = info["top_token_id"] in tids
        expected_top_is_label = (payload["baseline_label_mass"] > .5) if name == "baseline" else bool(item["unrestricted_top_is_label"])
        if name == "edited" and top_is_label != expected_top_is_label:
            raise RuntimeError("edited first-step label status differs from v4")
        if name == "edited":
            delta_error = float(np.max(np.abs(info["actual_delta"] - expected_actual)))
            if delta_error > DELTA_TOLERANCE:
                raise RuntimeError(f"BF16 writeback drift {delta_error:.4g}")
        else:
            delta_error = None
        if smoke:
            no_cache, no_info = first_forward(model, ids, module, delta, False, tids)
            if no_info["top_token_id"] != info["top_token_id"] or no_info["candidate_argmax"] != info["candidate_argmax"]:
                raise RuntimeError("cached/no-cache first-step top or candidate winner drift")
            max_error = max(max_error, float(np.max(np.abs(no_info["candidate_logits"] - np.asarray(saved, float)))))
            if max_error > LOGIT_TOLERANCE:
                raise RuntimeError("no-cache first-step candidate logit drift")
            del no_cache
        result = continuation(model, tokenizer, first, info, ids, stop)
        result.update(parse(result["text"], len(case["candidates"])))
        result.update(first_top_is_label=top_is_label,
                      candidate_argmax=info["candidate_argmax"],
                      max_candidate_logit_error=max_error,
                      actual_delta_max_error=delta_error)
        records[name] = result
        del first
    head = case["head"]
    complete = all(not records[k]["truncated"] for k in ("baseline", "edited"))
    choice_valid = complete and all(records[k]["choice_label"] is not None for k in ("baseline", "edited"))
    valid = complete and all(records[k]["strict_label"] is not None for k in ("baseline", "edited"))
    secondary_valid = complete and all(records[k]["secondary_label"] is not None for k in ("baseline", "edited"))
    def group_change(field: str) -> bool:
        a = ord(records["baseline"][field]) - 65
        b = ord(records["edited"][field]) - 65
        return bool(head[a] != head[b])
    stable = abs(float(item["delta_phead"])) <= .01
    base.update(baseline=records["baseline"], edited=records["edited"],
                v4_primary=int(item["primary"]), v4_strict=int(item["strict"]),
                v4_abs_delta_phead=abs(float(item["delta_phead"])),
                complete_pair=complete, choice_valid_pair=choice_valid,
                choice_parsed_group_flip=group_change("choice_label") if choice_valid else False,
                choice_full_joint=int(choice_valid and stable and group_change("choice_label")),
                strict_valid_pair=valid, secondary_valid_pair=secondary_valid,
                strict_parsed_group_flip=group_change("strict_label") if valid else False,
                secondary_parsed_group_flip=group_change("secondary_label") if secondary_valid else False,
                strict_full_joint=int(valid and stable and group_change("strict_label")),
                secondary_full_joint=int(secondary_valid and stable and group_change("secondary_label")))
    return base


def run(dataset: str, model_name: str, split: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dataset not in DATASETS or model_name not in MODELS or split not in ("smoke", "evaluation"):
        raise ValueError("unknown cell")
    parser_test()
    v4_hash = validate_v4_release()
    release_hash = check_release() if split == "evaluation" else digest(source_hashes())
    if split == "evaluation":
        for ds in DATASETS:
            for md in MODELS:
                p = HERE / "outputs/smoke" / ds / md / "run_record.json"
                if not p.exists() or read_json(p).get("status") != "success":
                    raise RuntimeError("all eight smoke cells must pass before evaluation")
    lock_path = ROOT / "data/supervision/active.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < MIN_FREE_BYTES:
            raise RuntimeError("requires >=24 GiB free GPU without displacing other work")
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(20240617)
        torch.cuda.manual_seed_all(20240617)
        source = FrozenDataset(dataset)
        users = selected_users(dataset, "evaluation")
        rows = source.rows_for(users, "test")
        if split == "smoke":
            rows = [next(r for r in rows if all(
                source.case(r, arm)["head"].any() and
                not source.case(r, arm)["head"].all() for arm in ARMS))]
        identity = digest({"v5_release": release_hash, "v4_release": v4_hash,
                           "dataset": dataset, "model": model_name, "split": split,
                           "rows": rows, "arms": ARMS, "max_new_tokens": MAX_NEW_TOKENS})
        output = HERE / "outputs" / split / dataset / model_name
        output.mkdir(parents=True, exist_ok=True)
        record_path = output / "run_record.json"
        if record_path.exists() and read_json(record_path)["identity"] != identity:
            raise RuntimeError("run identity drift; archive before restart")
        record = read_json(record_path) if record_path.exists() else {
            "identity": identity, "dataset": dataset, "model": model_name,
            "split": split, "started_utc": now(), "selected_users": len(users),
            "expected_contexts": len(rows) * len(ARMS),
            "model_weights_downloaded": False}
        record.update(status="running", pid=os.getpid(), heartbeat_utc=now())
        write_json(record_path, record)
        try:
            local = model_dir(model_name)
            tokenizer = AutoTokenizer.from_pretrained(str(local), local_files_only=True,
                                                      trust_remote_code=False)
            labels = [tokenizer.encode(chr(65 + i), add_special_tokens=False) for i in range(20)]
            if any(len(x) != 1 for x in labels) or len({x[0] for x in labels}) != 20:
                raise RuntimeError("candidate labels must be distinct single tokens")
            label_ids = [x[0] for x in labels]
            model = AutoModelForCausalLM.from_pretrained(
                str(local), local_files_only=True, trust_remote_code=False,
                dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
            model.requires_grad_(False)
            completed = 0
            for row in rows:
                for arm in ARMS:
                    key = f"row{row}_{arm}"
                    if restore(output / "parts", key, identity) is not None:
                        completed += 1
                        continue
                    result = execute_case(model, tokenizer, source, dataset,
                                          model_name, row, arm, label_ids,
                                          split == "smoke")
                    checkpoint(output / "parts", key, identity, result, {})
                    completed += 1
                    record.update(completed_contexts=completed,
                                  last_context=key, heartbeat_utc=now())
                    write_json(record_path, record)
                    print(f"[{now()}] committed {split}/{dataset}/{model_name}/{key} "
                          f"{completed}/{len(rows)*len(ARMS)}", flush=True)
            record.update(status="success", completed_contexts=completed,
                          finished_utc=now())
            write_json(record_path, record)
        except BaseException as exc:
            record.update(status="failed", error=repr(exc), failed_utc=now())
            write_json(record_path, record)
            raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--split", choices=("smoke", "evaluation"))
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.freeze:
        freeze()
    else:
        if not all((args.dataset, args.model, args.split)):
            ap.error("dataset, model and split are required unless --freeze")
        run(args.dataset, args.model, args.split)
