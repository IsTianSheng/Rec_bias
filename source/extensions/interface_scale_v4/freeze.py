"""Lock the v4 evaluation only after all development smoke contexts pass audit."""
from __future__ import annotations

import json
import sys

from data import HERE, ROOT
from verify import audit, DATASETS, MODELS
from audit_results import check_cell
from run_context import source_identity

sys.path.insert(0, str(ROOT / "code"))
from common import model_dir, read_json, sha, write_json  # noqa: E402


def freeze() -> dict:
    current = audit()
    saved = read_json(HERE / "audit_inputs.json")
    if current != saved:
        raise RuntimeError("input audit changed; rerun static verification")
    for ds in DATASETS:
        for model in MODELS:
            if not (HERE / "outputs/smoke" / ds / model / "run_record.json").exists():
                raise RuntimeError(f"GPU smoke not complete: {ds}/{model}")
    smoke = {ds: {model: check_cell(ds, model, "smoke") for model in MODELS}
             for ds in DATASETS}
    model_files = {}
    for model in MODELS:
        path = model_dir(model)
        weights = sorted(path.glob("*.safetensors"))
        if not weights:
            raise RuntimeError("missing local safetensors: " + model)
        for file in weights + [path / "config.json", path / "tokenizer_config.json"]:
            st = file.stat()
            model_files[str(file)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    release = {"version": "interface_scale_v4", "status": "frozen_before_evaluation",
               "sources": source_identity(), "inputs": current["files"],
               "input_audit_sha256": sha(HERE / "audit_inputs.json"),
               "sampling_bias_sha256": sha(HERE / "candidate_sampling_bias_report.json"),
               "smoke": smoke, "model_files": model_files,
               "reference": "frozen controllability_v2/external_validation_v3 K20 prefill",
               "selected_evaluation_users_per_dataset": 128,
               "selected_permutations_per_user": 3,
               "arms": ["k10_prefill", "k20_generation", "k10_generation"]}
    path = HERE / "release.json"
    if path.exists() and read_json(path) != release:
        raise RuntimeError("existing release differs; preserve version")
    write_json(path, release)
    return release


if __name__ == "__main__":
    frozen = freeze()
    print(json.dumps({"status": frozen["status"], "smoke": frozen["smoke"]}))
