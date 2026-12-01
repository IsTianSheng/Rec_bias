"""Retry only platform GPU-bootstrap failures; stop on scientific/code errors."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from data import HERE

RETRY_SECONDS = 300


def now():
    return datetime.now(timezone.utc).isoformat()


def write_status(value):
    path = HERE / "supervisor_state.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def main():
    with (HERE / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"status": "running", "pid": os.getpid(), "started_utc": now(),
                 "attempts": 0, "retry_seconds": RETRY_SECONDS}
        while True:
            state["attempts"] += 1
            state["last_attempt_utc"] = now()
            write_status(state)
            with (HERE / "supervisor.log").open("a") as log:
                log.write(f"\n{now()} pipeline attempt {state['attempts']}\n")
                log.flush()
                result = subprocess.run([sys.executable, "-u", str(HERE / "pipeline.py")],
                                        cwd=HERE, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT)
            state["last_returncode"] = result.returncode
            state["last_finished_utc"] = now()
            if result.returncode == 0:
                state["status"] = "complete"
                write_status(state)
                return
            pipeline = json.loads((HERE / "pipeline_state.json").read_text())
            key = pipeline.get("active_job")
            job = pipeline.get("jobs", {}).get(key, {})
            text = (HERE / "pipeline.log").read_text(errors="replace")[-4096:]
            if job.get("returncode") == 151 and "[bootstrap] Fail to finish initialization" in text:
                state["status"] = "waiting_for_gpu_bootstrap"
                state["last_failed_job"] = key
                write_status(state)
                time.sleep(RETRY_SECONDS)
                state["status"] = "running"
                continue
            state["status"] = "failed_non_bootstrap"
            state["last_failed_job"] = key
            write_status(state)
            raise RuntimeError(f"pipeline failed in {key}; inspect pipeline.log")


if __name__ == "__main__":
    main()
