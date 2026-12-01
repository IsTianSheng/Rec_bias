"""Sequential, restartable complete-answer evaluation and audit queue."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = HERE / "pipeline_state.json"
GEN = HERE / "generate_answers.py"
ANALYZE = HERE / "analyze_answers.py"
DATASETS = ("ml1m", "amazon_beauty", "ml25m", "steam")
MODELS = ("Qwen3-8B", "Llama-3.1-8B-Instruct")


def write_state(value: dict) -> None:
    from datetime import datetime, timezone
    value["updated_utc"] = datetime.now(timezone.utc).isoformat()
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(STATE)


def run_command(args: list[str], state: dict, stage: str) -> None:
    state.update(status="running", stage=stage)
    write_state(state)
    print("STAGE", stage, flush=True)
    subprocess.run([sys.executable, "-u", *args], check=True, cwd=HERE)


def main() -> None:
    state = json.loads(STATE.read_text()) if STATE.exists() else {"status": "new"}
    try:
        for dataset in DATASETS:
            for model in MODELS:
                smoke = HERE / "outputs/smoke" / dataset / model / "run_record.json"
                if not smoke.exists() or json.loads(smoke.read_text()).get("status") != "success":
                    run_command([str(GEN), "--dataset", dataset, "--model", model,
                                 "--split", "smoke"], state, f"smoke/{dataset}/{model}")
        run_command([str(GEN), "--freeze"], state, "freeze")
        for dataset in DATASETS:
            for model in MODELS:
                record = HERE / "outputs/evaluation" / dataset / model / "run_record.json"
                if record.exists() and json.loads(record.read_text()).get("status") == "success":
                    continue
                run_command([str(GEN), "--dataset", dataset, "--model", model,
                             "--split", "evaluation"], state,
                            f"evaluation/{dataset}/{model}")
        run_command([str(ANALYZE)], state, "independent_audit_and_analysis")
        state.update(status="complete", stage="complete")
        write_state(state)
        print("PASS: complete-answer queue and independent audit finished", flush=True)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        write_state(state)
        raise


if __name__ == "__main__":
    main()
