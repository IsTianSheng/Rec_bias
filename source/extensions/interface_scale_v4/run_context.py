"""Resumable GPU runner for the frozen two-factor ranking-interface extension."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data import HERE, ROOT, VARIANTS, FrozenDataset, selected_users

sys.path[:0] = [str(ROOT / "extensions/external_validation_v3/code"),
                str(ROOT / "code"), str(ROOT / "engineering")]
from common import digest, environment, model_dir, read_json, sha, write_json  # noqa: E402
from experiment import Engine, context  # noqa: E402
from lib import checkpoint, restore, now, log  # noqa: E402
from suffix_execution import capture_suffix_inputs  # noqa: E402

CONTROL = {"trust_radius": 0.005, "updates": 10,
           "sensitivity_epsilon": [0.005, 0.01, 0.02]}
CHOICES = {"projected_dose": 0.05, "penalty_method": "penalty_1"}
MODELS = ("Qwen3-8B", "Llama-3.1-8B-Instruct")
DATASETS = ("ml1m", "amazon_beauty", "ml25m", "steam")


def source_identity() -> dict:
    paths = [HERE / "PLAN.md", HERE / "data.py", HERE / "verify.py",
             HERE / "run_context.py", HERE / "audit_results.py", HERE / "freeze.py",
             HERE / "analyze.py", HERE / "pipeline.py", HERE / "test_cpu.py",
             HERE / "supervisor.py",
             ROOT / "extensions/external_validation_v3/code/experiment.py",
             ROOT / "extensions/external_validation_v3/code/lib.py",
             ROOT / "code/common.py",
             ROOT / "code/geometry.py", ROOT / "code/live.py",
             ROOT / "code/suffix_execution.py", ROOT / "engineering/controller_math.py",
             ROOT / "engineering/run_endpoint_controller.py"]
    return {str(p): sha(p) for p in paths}


def validate_release() -> str:
    release_path = HERE / "release.json"
    release = read_json(release_path)
    if release["sources"] != source_identity():
        raise RuntimeError("v4 source drift; create a new version")
    if sha(HERE / "audit_inputs.json") != release["input_audit_sha256"]:
        raise RuntimeError("v4 input audit drift")
    if sha(HERE / "candidate_sampling_bias_report.json") != release["sampling_bias_sha256"]:
        raise RuntimeError("v4 sampling-bias report drift")
    for path, expected in release["inputs"].items():
        if sha(path) != expected:
            raise RuntimeError("v4 input drift: " + path)
    for path, expected in release["model_files"].items():
        stat = Path(path).stat()
        if stat.st_size != expected["size"] or stat.st_mtime_ns != expected["mtime_ns"]:
            raise RuntimeError("v4 local model drift: " + path)
    return sha(release_path)


def run(dataset: str, model: str, split: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dataset not in DATASETS or model not in MODELS or split not in ("smoke", "evaluation"):
        raise ValueError("unknown dataset, model, or split")
    release_hash = validate_release() if split == "evaluation" else digest(source_identity())
    if split == "evaluation":
        for ds in DATASETS:
            for md in MODELS:
                smoke = HERE / "outputs/smoke" / ds / md / "run_record.json"
                if not smoke.exists() or read_json(smoke).get("status") != "success":
                    raise RuntimeError("all 8 development smoke jobs must pass before evaluation")
    lock_path = ROOT / "data/supervision/active.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 24 * 1024**3:
            raise RuntimeError("requires free GPU without displacing other work")
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(20240617)
        torch.cuda.manual_seed_all(20240617)
        source = FrozenDataset(dataset)
        users = selected_users(dataset, split)
        rows = source.rows_for(users, "test" if split == "evaluation" else "development")
        if split == "smoke":
            rows = rows[:1]
        identity = digest({"release": release_hash, "dataset": dataset,
                           "model": model, "split": split, "arms": VARIANTS,
                           "users": users, "rows": rows})
        output = HERE / "outputs" / split / dataset / model
        output.mkdir(parents=True, exist_ok=True)
        record_path = output / "run_record.json"
        if record_path.exists() and read_json(record_path)["identity"] != identity:
            raise RuntimeError("run identity drift; archive before restart")
        record = read_json(record_path) if record_path.exists() else {
            "identity": identity, "dataset": dataset, "model": model, "split": split,
            "started_utc": now(), "selected_users": len(users), "selected_prompts": len(rows),
            "expected_contexts": len(rows) * len(VARIANTS), "environment": environment(),
            "model_weights_downloaded": False}
        record.update(status="running", pid=os.getpid(), heartbeat_utc=now())
        write_json(record_path, record)
        try:
            model_path = model_dir(model)
            log("Loading local model " + str(model_path))
            tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True,
                                                trust_remote_code=False)
            label_ids = [tok.encode(chr(65 + i), add_special_tokens=False) for i in range(20)]
            if any(len(ids) != 1 for ids in label_ids) or len({ids[0] for ids in label_ids}) != 20:
                raise RuntimeError("non-unique/multitoken labels")
            lm = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True,
                trust_remote_code=False, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
            lm.requires_grad_(False)
            site = round(len(lm.model.layers) * 0.75)
            completed = 0
            for row in rows:
                for arm in VARIANTS:
                    key = f"row{row}_{arm}"
                    if restore(output / "parts", key, identity) is not None:
                        completed += 1
                        continue
                    case = source.case(row, arm)
                    payload = {"dataset": dataset, "model": model, "split": split,
                               "row": row, "typed_user": str(case["meta"].typed_user),
                               "id": str(case["meta"].id), "variant": arm,
                               "site": site, "group": "head20",
                               "candidate_count": len(case["candidates"]),
                               "candidates": case["candidates"],
                               "selected_indices": case["selected_indices"],
                               "positive_position": case["positive_position"],
                               "head": case["head"].tolist(), "pop": case["pop"].tolist(),
                               "prompt_sha256": hashlib.sha256(case["prompt"].encode()).hexdigest()}
                    if case["head"].all() or not case["head"].any():
                        payload.update(undefined=True, reason="single_group", outcomes=[])
                        checkpoint(output / "parts", key, identity, payload, {})
                    else:
                        kwargs = {"enable_thinking": False} if model.startswith("Qwen") else {}
                        rendered = tok.apply_chat_template(
                            [{"role": "user", "content": case["prompt"]}],
                            tokenize=False, add_generation_prompt=True, **kwargs
                        ) + case["assistant_prefix"]
                        tokens = tok(rendered, add_special_tokens=False)["input_ids"]
                        if len(tokens) > 4096:
                            raise RuntimeError("prompt exceeds 4096 tokens; no truncation")
                        enc = {"input_ids": torch.tensor([tokens] * 4, device="cuda:0"),
                               "attention_mask": torch.ones((4, len(tokens)), dtype=torch.long,
                                                            device="cuda:0")}
                        cache = {}
                        with torch.no_grad(), capture_suffix_inputs(lm, [site], cache):
                            native = lm(**enc, use_cache=False, logits_to_keep=1).logits
                        with torch.no_grad():
                            repeat = lm(**enc, use_cache=False, logits_to_keep=1).logits
                        if not torch.equal(native, repeat) or not torch.equal(
                                native[:3], native[:1].expand(3, -1, -1)):
                            raise RuntimeError("baseline repeat/replica mismatch")
                        tids = torch.tensor([ids[0] for ids in label_ids[:len(case["candidates"])]],
                                            device="cuda:0")
                        baseline = native[0, -1, tids].float().cpu().numpy().astype(float)
                        engine = Engine(lm, enc, cache, site, tids, case["head"])
                        meta = SimpleNamespace(positive_position=case["positive_position"],
                                               mainstream=float(case["meta"].mainstream))
                        started = time.monotonic()
                        result, arrays = context(engine, meta, case["pop"], case["head"],
                                                 CONTROL, "primary", False, False, CHOICES)
                        if not np.array_equal(np.asarray(result["baseline_logits"]), baseline):
                            raise RuntimeError("controller baseline differs from native capture")
                        payload.update(result)
                        payload.update(undefined=False, input_ids=tokens,
                                       rendered_prompt=rendered,
                                       rendered_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                                       seconds=time.monotonic() - started)
                        checkpoint(output / "parts", key, identity, payload, arrays)
                        del cache, native, repeat
                    completed += 1
                    record.update(completed_contexts=completed, heartbeat_utc=now(),
                                  last_context=key)
                    write_json(record_path, record)
                    log(f"committed {split}/{dataset}/{model}/{key} {completed}/{len(rows)*len(VARIANTS)}")
            record.update(status="success", finished_utc=now(), completed_contexts=completed)
            write_json(record_path, record)
        except BaseException as exc:
            record.update(status="failed", error=repr(exc), failed_utc=now())
            write_json(record_path, record)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--split", required=True, choices=["smoke", "evaluation"])
    args = parser.parse_args()
    run(args.dataset, args.model, args.split)
