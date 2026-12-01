"""Local-only inputs, strict receipts, and immutable per-attempt output paths."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
PROTOCOL = ROOT / "protocol/study_v1.json"


def sha(path):
    h = hashlib.sha256()
    last = time.monotonic()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
            if time.monotonic() - last > 25:
                print(f"[hash heartbeat] {path}", flush=True)
                last = time.monotonic()
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                              allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def config():
    return read_json(PROTOCOL)


def code_closure():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "code").glob("*.py"))}


def protocol_closure():
    """Bind every scientific JSON annex, excluding generated test release receipts."""
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / 'protocol').glob('*.json'))
            if not p.name.startswith('test_release_')}


def environment():
    libs = {}
    for name in ("numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "torch",
                 "transformers", "safetensors"):
        try:
            libs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            libs[name] = None
    import torch
    return {"python": sys.version, "platform": platform.platform(), "libraries": libs,
            "cuda_available": torch.cuda.is_available(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cuda_matmul_TF32_allowed": torch.backends.cuda.matmul.allow_tf32,
            "cuda_device_count": torch.cuda.device_count(),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}


class Run:
    def __init__(self, stage, dataset="all", model="all"):
        self.start = time.time()
        self.id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
        self.path = ROOT / "results" / stage / dataset / "core55" / model / self.id
        self.path.mkdir(parents=True, exist_ok=False)
        self.record = {"run_id": self.id, "stage": stage, "dataset": dataset,
                       "model_tag": model, "core": "core55", "seed": config()["master_seed"],
                       "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "git_hash": None, "git_note": "workspace has no available git executable",
                       "argv": sys.argv, "protocol_sha256": sha(PROTOCOL),
                       "source_closure": code_closure(), "protocol_closure": protocol_closure(), "environment": environment(),
                       "status": "running", "inputs": {}, "errors": []}
        snapshot = self.path / "code_snapshot"
        snapshot.mkdir()
        for name, expected in self.record["source_closure"].items():
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
            if sha(target) != expected:
                raise RuntimeError("source changed during snapshot")
        for name, expected in self.record['protocol_closure'].items():
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
            if sha(target) != expected: raise RuntimeError('protocol changed during snapshot')
        shutil.copyfile(PROTOCOL, snapshot / "study_v1.json")
        self.save()

    def save(self):
        write_json(self.path / "run_record.json", self.record)

    def input(self, path):
        path = Path(path).resolve()
        v = sha(path)
        self.record["inputs"][str(path)] = v
        self.save()
        return v

    def note(self, msg):
        print(f"[{self.id}] {msg}", flush=True)

    def __enter__(self):
        return self

    def __exit__(self, typ, exc, tb):
        self.record["status"] = "success" if typ is None else "failed"
        if exc:
            self.record["errors"].append("".join(traceback.format_exception(typ, exc, tb)))
        self.record["wall_seconds"] = time.time() - self.start
        self.record["outputs"] = {str(p.relative_to(self.path)): sha(p)
                                  for p in self.path.rglob("*")
                                  if p.is_file() and p.name != "run_record.json"}
        self.save()
        self.note(f"status={self.record['status']} wall={self.record['wall_seconds']:.1f}s")
        return False


def data_dir(dataset):
    return PROJECT / config()["lineage"] / "data/trainonly_v3" / dataset


def cache_path(dataset, model):
    return PROJECT / config()["lineage"] / "caches/trainonly_v3" / dataset / model / "hidden_states.npz"


def model_dir(model):
    return Path(config()["model_root"]) / model


def pointer(dataset, model):
    return ROOT / "data/prepared" / dataset / model / "latest.json"


def prepared(dataset, model):
    p = read_json(pointer(dataset, model))
    if p["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError("prepared protocol changed: create a new prepare run")
    path = Path(p["path"])
    for name, expected in p["outputs"].items():
        if sha(path / name) != expected:
            raise ValueError(f"prepared file drift: {name}")
    return path


def require_fixtures():
    path = ROOT / "data/fixtures_latest.json"
    if not path.exists():
        raise RuntimeError("run fixtures before production")
    result = read_json(path)
    if result["status"] != "passed" or result["source_closure"] != code_closure():
        raise RuntimeError("production source changed or fixtures failed; rerun fixtures")
    tests = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "tests").glob("test_*.py"))}
    if result["test_hashes"] != tests:
        raise RuntimeError("fixture source changed; rerun fixtures")
