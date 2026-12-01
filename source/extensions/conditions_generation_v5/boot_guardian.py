"""Resume the frozen v5 queue after a retained-container restart."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE / "pipeline.py"
STATE = HERE / "pipeline_state.json"
GUARD_STATE = HERE / "boot_guardian_state.json"
LOCK = HERE / "boot_guardian.lock"
LOG = HERE / "boot_guardian.log"
PIPELINE_LOG = HERE / "pipeline_background.log"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_state(status: str, **kwargs) -> None:
    record = {"status": status, "heartbeat_utc": now(), "pid": os.getpid(), **kwargs}
    tmp = GUARD_STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(GUARD_STATE)


def pipeline_pids() -> list[int]:
    found = []
    suffix = b"conditions_generation_v5/pipeline.py"
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            args = (path / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(arg.endswith(suffix) for arg in args if arg):
            found.append(int(path.name))
    return found


def pipeline_status() -> str:
    if not STATE.exists():
        return "missing"
    return json.loads(STATE.read_text()).get("status", "unknown")


def gpu_ready() -> bool:
    code = "import torch; raise SystemExit(0 if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=24*1024**3 else 1)"
    try:
        result = subprocess.run([sys.executable, "-c", code],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, timeout=45)
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def main(once: bool) -> None:
    with LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Existing v5 boot guardian retained", flush=True)
            return
        while True:
            status = pipeline_status()
            if status == "complete":
                write_state("complete")
                return
            if status == "failed":
                write_state("stopped_scientific_failure")
                return
            running = pipeline_pids()
            if running:
                write_state("adopting_live_pipeline", pipeline_pids=running)
            elif gpu_ready():
                with PIPELINE_LOG.open("a") as log:
                    child = subprocess.Popen([sys.executable, "-u", str(PIPELINE)],
                                             cwd=HERE, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True)
                write_state("launched_recovery", pipeline_pids=[child.pid])
            else:
                write_state("waiting_for_gpu")
            if once:
                return
            time.sleep(30)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    main(args.once)
