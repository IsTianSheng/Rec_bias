"""Run two K20 controllers using the audited v3 model suffix and BF16 writeback."""
import argparse
import fcntl
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "external_validation_v3"
sys.path.insert(0, str(V3 / "code"))
from experiment import Engine, capture_suffix_inputs, features, limit_update, minimum_step
from geometry import endpoints
from lib import ROOT, checkpoint, digest, model_dir, read_json, restore, sha, sources, write_json
from prepare_validation import MODELS


def band_step(gq, gm, q, margin, qlo, qhi, sign, tau):
    """Minimum norm step satisfying the linearized probability band and margin."""
    rows = np.stack([gq, -gq, -sign * gm])
    thresholds = np.array([qlo - q, q - qhi, tau + sign * margin])
    candidates = [np.zeros_like(gq)]
    for idx in range(3):
        squared = rows[idx] @ rows[idx]
        if squared > 1e-24:
            candidates.append(thresholds[idx] * rows[idx] / squared)
    for idx in (0, 1):
        matrix = rows[[idx, 2]]
        candidates.append(np.linalg.lstsq(matrix, thresholds[[idx, 2]], rcond=1e-6)[0])
    feasible = [u for u in candidates if np.all(rows @ u >= thresholds - 1e-9)]
    if feasible:
        return min(feasible, key=np.linalg.norm), False
    # Degenerate linearizations can have no feasible step.
    nearest_q = np.clip(q, qlo, qhi)
    return minimum_step(gq, gm, nearest_q - q, -sign * tau - margin)[0], True


def run_policy(engine, start, g, row, release, policy):
    p0, q0 = g["p0"], g["q0"]
    sign = 1 if g["initial_head"] else -1
    epsilon, tau, budget = (release[k] for k in ("epsilon", "strict_margin", "budget"))
    qlo, qhi = logit(np.clip([p0 - epsilon, p0 + epsilon], 1e-15, 1 - 1e-15))
    steps = release["updates"]
    current = start
    forwards, backwards = engine.suffix_calls, engine.backward_calls
    timer = monotonic()
    trace = []
    reason = "output_gate"
    if g["weak_admitted"]:
        reason = "update_limit"
        for i in range(steps):
            q, m = (current["state"][k] for k in ("q", "margin"))
            if sign * m <= -tau and abs(expit(q) - p0) <= epsilon:
                reason = "strict_accept"
                break
            fallback = False
            if policy == "joint":
                step, _ = minimum_step(current["gq"], current["gm"], q0 - q, -sign * tau - m)
            else:
                step, fallback = band_step(current["gq"], current["gm"], q, m, qlo, qhi, sign, tau)
            request = limit_update(current["request"], step,
                                   release["trust_radius"] * engine.hn, budget * engine.hn)
            previous = current
            current = engine.evaluate(request, budget, i < steps - 1)
            trace.append({"iteration": i + 1, "fallback": fallback,
                          "q": current["state"]["q"], "margin": current["state"]["margin"],
                          "norm": float(np.linalg.norm(current["actual"]) / engine.hn)})
            if np.array_equal(current["actual"], previous["actual"]):
                reason = "writeback_stall"
                break
    online_seconds = monotonic() - timer
    engine.audit(current)
    state = current["state"]
    stable = bool(abs(expit(state["q"]) - p0) <= epsilon)
    flip = bool(state["head_choice"] != start["state"]["head_choice"])
    strict = flip and stable and sign * state["margin"] <= -tau
    if strict:
        reason = "strict_accept"
    utility = endpoints(current["z"], engine.head, np.asarray(row["pop"]),
                        row["positive_position"], row["historical_logpop"])
    result = dict(policy=policy, primary=flip and stable, strict=strict, reason=reason,
                  suffix_calls=engine.suffix_calls - forwards, backward_calls=engine.backward_calls - backwards,
                  seconds=online_seconds, trace=trace,
                  actual_norm=float(np.linalg.norm(current["actual"]) / engine.hn),
                  logits=current["z"].tolist(), utility=utility)
    return result, current["actual"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("split", choices=("smoke", "evaluation"))
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    release_path = HERE / "release.json"
    release = read_json(release_path)
    for file, expected in release["files"].items():
        assert sha(HERE / file) == expected
    assert release["engine_sources"] == sources()
    for file, expected in release["model_files"].items():
        stat = Path(file).stat()
        assert {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns} == expected
    if args.split == "evaluation":
        for model in MODELS:
            receipt = read_json(HERE / "outputs/smoke" / model / "summary.json")
            assert receipt["release"] == sha(release_path) and receipt["defined"] > 0
    lock = (ROOT / "data/supervision/active.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 24 * 1024**3:
        raise RuntimeError("Free CUDA device required.")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20240617)
    model_path = model_dir(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    ids = [tokenizer.encode(v, add_special_tokens=False) for v in "ABCDEFGHIJKLMNOPQRST"]
    assert all(len(x) == 1 for x in ids) and len(set(x[0] for x in ids)) == 20
    tids = torch.tensor([x[0] for x in ids], device="cuda")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval().requires_grad_(False)
    site = round(.75 * len(model.model.layers))
    identity = digest({"release": sha(release_path), "model": args.model, "split": args.split, "site": site})
    folder = HERE / "outputs" / args.split / args.model
    records = folder / "parts"
    count = defined = 0
    timer = monotonic()
    for line in (HERE / "cohort.jsonl").read_text().splitlines():
        import json
        row = json.loads(line)
        if row["smoke"] != (args.split == "smoke"):
            continue
        key = f"row{row['row']}"
        existing = restore(records, key, identity)
        if existing is not None:
            count += 1
            defined += existing["defined"]
            continue
        head = np.asarray(row["head"], dtype=bool)
        payload = {"row": row["row"], "user": row["user"], "defined": bool(head.any() and not head.all())}
        arrays = {}
        if payload["defined"]:
            kwargs = {"enable_thinking": False} if args.model.startswith("Qwen") else {}
            prefix = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                                   tokenize=False, add_generation_prompt=True, **kwargs)
            tokens = tokenizer(prefix + "The best option is <", add_special_tokens=False)["input_ids"]
            assert len(tokens) <= 4096
            enc = {"input_ids": torch.tensor([tokens] * 4, device="cuda"),
                   "attention_mask": torch.ones((4, len(tokens)), dtype=torch.long, device="cuda")}
            cache = {}
            with torch.no_grad(), capture_suffix_inputs(model, [site], cache):
                native = model(**enc, use_cache=False, logits_to_keep=1).logits
            assert torch.equal(native[:3], native[:1].expand(3, -1, -1))
            engine = Engine(model, enc, cache, site, tids, head)
            initial = engine.evaluate(np.zeros_like(engine.h), release["budget"], True)
            assert torch.equal(native, initial["_full"])
            if args.split == "smoke":
                engine.audit_gradients(initial)
            g = features(engine.h, initial["gq"], initial["gm"], initial["state"], head)
            payload["geometry"] = g
            payload["base_logits"] = initial["z"].tolist()
            payload["baseline"] = endpoints(initial["z"], head, np.asarray(row["pop"]),
                                            row["positive_position"], row["historical_logpop"])
            payload["policies"] = {}
            for policy in ("joint", "band"):
                result, actual = run_policy(engine, initial, g, row, release, policy)
                payload["policies"][policy] = result
                arrays[policy] = actual
            del engine, initial, native, cache
        checkpoint(records, key, identity, payload, arrays)
        count += 1
        defined += payload["defined"]
        if count % 12 == 0:
            print(f"{args.model} {args.split} committed {count} prompts", flush=True)
    expected = release["smoke_users" if args.split == "smoke" else "evaluation_users"] * 3
    assert count == expected
    write_json(folder / "summary.json", {"release": sha(release_path), "identity": identity,
               "prompts": count, "defined": defined, "seconds": monotonic() - timer})


if __name__ == "__main__":
    main()
