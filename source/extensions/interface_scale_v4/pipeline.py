"""Foreground serial queue; atomic contexts resume after interruption/restart."""
from __future__ import annotations

import fcntl
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from data import HERE

sys.path.insert(0, str(HERE.parents[1] / "code"))
from common import read_json, write_json  # noqa: E402

DATASETS = ("ml1m", "amazon_beauty", "ml25m", "steam")
MODELS = ("Qwen3-8B", "Llama-3.1-8B-Instruct")


def jobs():
    yield "static_audit", ["verify.py"]
    yield "cpu_fixture", ["test_cpu.py"]
    for ds in DATASETS:
        for model in MODELS:
            yield f"smoke/{ds}/{model}", ["run_context.py", "--dataset", ds,
                                          "--model", model, "--split", "smoke"]
    yield "audit_smoke", ["audit_results.py", "--split", "smoke"]
    yield "freeze", ["freeze.py"]
    for ds in DATASETS:
        for model in MODELS:
            yield f"evaluation/{ds}/{model}", ["run_context.py", "--dataset", ds,
                                               "--model", model, "--split", "evaluation"]
    yield "audit_evaluation", ["audit_results.py", "--split", "evaluation"]
    yield "analysis", ["analyze.py"]


def main():
    lock_path = HERE / "pipeline.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = HERE / "pipeline_state.json"
        state = read_json(state_path) if state_path.exists() else {"jobs": {}}
        state["status"] = "running"
        write_json(state_path, state)
        log_path = HERE / "pipeline.log"
        for key, argv in jobs():
            if state["jobs"].get(key, {}).get("status") == "success":
                continue
            previous = state["jobs"].get(key, {})
            old_pid = previous.get("pid")
            old_cmd = Path("/proc") / str(old_pid) / "cmdline"
            if old_pid and old_cmd.exists():
                command_line = old_cmd.read_bytes().replace(b"\0", b" ").decode(errors="replace")
                if str(HERE / argv[0]) in command_line:
                    while old_cmd.exists():
                        state["heartbeat_utc"] = datetime.now(timezone.utc).isoformat()
                        write_json(state_path, state)
                        time.sleep(10)
                    if key.startswith(("smoke/", "evaluation/")):
                        _, ds, model = key.split("/")
                        record_path = HERE / "outputs" / key.split("/")[0] / ds / model / "run_record.json"
                        if record_path.exists() and read_json(record_path).get("status") == "success":
                            state["jobs"][key]["status"] = "success"
                            write_json(state_path, state)
                            continue
            command = [sys.executable, "-u", str(HERE / argv[0])] + argv[1:]
            state["jobs"][key] = {"status": "running", "command": command}
            state["active_job"] = key
            write_json(state_path, state)
            with log_path.open("a") as log:
                log.write("\nSTART " + key + "\n")
                log.flush()
                child = subprocess.Popen(command, cwd=HERE, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
                state["jobs"][key]["pid"] = child.pid
                write_json(state_path, state)
                while child.poll() is None:
                    state["heartbeat_utc"] = datetime.now(timezone.utc).isoformat()
                    write_json(state_path, state)
                    time.sleep(10)
            state["jobs"][key]["returncode"] = child.returncode
            state["jobs"][key]["status"] = "success" if child.returncode == 0 else "failed"
            write_json(state_path, state)
            if child.returncode:
                state["status"] = "failed"
                write_json(state_path, state)
                raise RuntimeError(f"{key} failed; see {log_path}")
        state["status"] = "complete"
        state.pop("active_job", None)
        write_json(state_path, state)
        print(json.dumps({"status": "complete", "jobs": len(state["jobs"])}))


if __name__ == "__main__":
    main()
