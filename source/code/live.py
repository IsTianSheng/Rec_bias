"""Fresh forwards, genuine suffix gradients, and actual-dtype edit receipts."""
from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd

from common import (ROOT, PROTOCOL, Run, cache_path, config, model_dir,
                    prepared, read_json, require_fixtures, sha, write_json)
from dataio import (historical_pad_lengths, historical_padding_flags, load_cell,
                    repeated_envelope, select_rows)
from geometry import direction_bank, effect_record, group_state


def output_tensor(out):
    return out[0] if isinstance(out, tuple) else out


def replace_output(out, value):
    return (value,) + out[1:] if isinstance(out, tuple) else value


@contextmanager
def edit_hook(module, delta=None, gradient=False, store=None):
    """Only last token. Leaf captures the real site, not a detached logit lens."""
    import torch
    store = {} if store is None else store

    def hook(_mod, _args, out):
        h = output_tensor(out)
        original = h[:, -1, :].detach().float()
        store["original"] = original
        if gradient:
            leaf = original.clone().requires_grad_(True)
            store["leaf"] = leaf
            replacement = leaf.to(h.dtype)
        elif delta is not None:
            request = torch.as_tensor(delta, dtype=torch.float32, device=h.device)
            replacement = (original + request).to(h.dtype)
            store["actual_delta"] = replacement.float().detach() - original
        else:
            return out
        new = h.clone()
        new[:, -1, :] = replacement
        return replace_output(out, new)

    handle = module.register_forward_hook(hook)
    try:
        yield store
    finally:
        handle.remove()


def verify_site(model, enc, idx):
    """Warm HF lazy hidden-state hooks first, then independently capture target."""
    import torch
    base = model.model
    L = len(base.layers)
    if not 0 < idx <= L:
        raise ValueError("invalid cache site")
    mod = base.norm if idx == L else base.layers[idx - 1]
    with torch.no_grad():
        warm = model(**enc, use_cache=False, output_hidden_states=True, logits_to_keep=1)
        del warm
        with edit_hook(mod) as store:
            out = model(**enc, use_cache=False, output_hidden_states=True, logits_to_keep=1)
        ref = out.hidden_states[idx][:, -1, :].float()
        rel = torch.linalg.vector_norm(store["original"] - ref) / torch.linalg.vector_norm(ref).clamp_min(1e-12)
    if float(rel) > 1e-5:
        raise ValueError(f"live hook/cache site mismatch idx={idx}, rel={float(rel)}")
    return mod, float(rel)


def live(dataset, model_tag, partition="development", users=16,
         microbatch=16, smoke=False, unlock_test=False, device="cuda:0", execution="native", role_controls=False):
    import torch
    require_fixtures()
    if execution not in ("native", "suffix"):
        raise ValueError("unknown execution backend")
    from suffix_execution import capture_suffix_inputs, edited_suffix
    if not torch.cuda.is_available():
        with Run("live_preflight", dataset, model_tag) as run:
            write_json(run.path / "blocked.json", {"reason": "GPU not exposed to this session",
                       "requested_stage": "live", "no_cpu_substitution": True})
            run.record["scientific_status"] = "not_run"
            run.record["delivery_status"] = "blocked_gpu"
        raise RuntimeError("GPU unavailable: live experiment not run; no weights downloaded")
    if not device.startswith("cuda"):
        raise ValueError("live uses CUDA; artificial CPU models are fixtures only")
    if partition == "test":
        lockpath = ROOT / "protocol" / f"test_release_{dataset}_{model_tag}.json"
        if not unlock_test or not lockpath.exists():
            raise RuntimeError("test locked: requires frozen qualification record and --unlock-test")
        release = read_json(lockpath)
        from common import code_closure, protocol_closure
        if release["protocol_sha256"] != sha(PROTOCOL) or release["source_closure"] != code_closure() or release.get("protocol_closure") != protocol_closure():
            raise RuntimeError("test release does not match code/protocol")
        for path, expected in release["artifacts"].items():
            if sha(path) != expected:
                raise RuntimeError(f"test release artifact drift: {path}")
    if partition not in ("development", "qualification", "test"):
        raise ValueError("live train rows are not an outcome evaluation partition")
    if users <= 0 or users > config()["development_max_users"]:
        raise ValueError("pilot user budget must be 1..128; full-size study needs a protocol amendment")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(config()["master_seed"])
    torch.cuda.manual_seed_all(config()["master_seed"])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    prep = prepared(dataset, model_tag)
    stage = ("role_smoke" if smoke else "role_live") if role_controls else ("live_smoke" if smoke else "live")
    with Run(stage, dataset, model_tag) as run:
        run.record["reportable"] = not smoke
        run.record["partition"] = partition
        run.record["role_controls"] = role_controls
        if role_controls:
            run.input(ROOT / "protocol/endpoint_geometry_v1.json")
        run.record["historical_test_reuse"] = partition == "test"
        run.save()
        run.input(prep / "directions.npz")
        run.input(cache_path(dataset, model_tag))
        cell = load_cell(dataset, model_tag)
        from common import data_dir
        token_path = data_dir(dataset) / 'token_ids' / (model_tag + '.parquet')
        run.input(token_path)
        frozen_tokens = pd.read_parquet(token_path)
        if frozen_tokens.id.tolist() != cell['table'].id.tolist():
            raise ValueError('historical token IDs are not in cache row order')
        pad_lengths = historical_pad_lengths(frozen_tokens.n_tokens.to_numpy(),
                         cell['meta']['batch_size'], cell['meta']['max_length'])
        padding_flags = historical_padding_flags(frozen_tokens.n_tokens.to_numpy(),
                         cell['meta']['batch_size'], cell['meta']['max_length'])
        active_slots = microbatch - 1
        if active_slots < 1: raise ValueError('one slot must remain a synthetic padding witness')
        md = model_dir(model_tag)
        wm = read_json(md / "model.safetensors.index.json")["weight_map"]
        for name in sorted(set(wm.values())) + ["config.json", "tokenizer.json", "tokenizer_config.json"]:
            run.note(f"bind local model file {name}"); run.input(md / name)
        free, total = torch.cuda.mem_get_info(device)
        if free < 12 * 1024 ** 3:
            raise RuntimeError(f"only {free / 1024**3:.1f} GiB free; do not displace other GPU jobs")
        tok = AutoTokenizer.from_pretrained(str(md), local_files_only=True, trust_remote_code=False)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        ids = [tok.encode(c, add_special_tokens=False) for c in "ABCDEFGHIJKLMNOPQRST"]
        if any(len(x) != 1 for x in ids) or len(set(x[0] for x in ids)) != 20:
            raise ValueError("candidate labels must be unique single tokens")
        token_ids = torch.tensor([x[0] for x in ids], device=device)
        run.note(f"load local model {md}; free GPU={free/1024**3:.1f}GiB")
        lm = AutoModelForCausalLM.from_pretrained(str(md), local_files_only=True,
             trust_remote_code=False, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        lm.requires_grad_(False)
        L = len(lm.model.layers)
        sites = sorted(set(max(1, min(L - 1, round(L * f))) for f in config()["layer_fractions"]))
        ii = select_rows(cell["table"], partition, min(users, 2) if smoke else users)
        if smoke:
            sites = [max(1, min(L - 1, round(L * .75)))]
        directions = np.load(prep / "directions.npz", allow_pickle=False)
        all_doses = [-.005, .005] if smoke else config()["signed_relative_doses"]
        rows_written, undefined, gates = 0, [], []
        parts_dir = run.path / "parts"
        parts_dir.mkdir()
        initial_param = next(lm.parameters()).detach().flatten()[:32].clone()
        verified_modules = {}

        def full_logits(enc):
            return lm(**enc, use_cache=False, logits_to_keep=1).logits

        def logits(enc):
            return full_logits(enc)[:, -1, :][:, token_ids].float()

        for n, rowidx in enumerate(ii):
            meta = cell["table"].iloc[rowidx]
            prompt = cell["rows"][rowidx]["prompt"]
            tokens = tok(prompt, add_special_tokens=False, truncation=False)["input_ids"]
            if tokens != frozen_tokens.iloc[rowidx].input_ids.tolist():
                raise RuntimeError('fresh tokenizer differs from frozen token sequence')
            if len(tokens) > 2048:
                raise ValueError(f"row {rowidx} >2048 tokens; no silent truncation")
            pad = int(pad_lengths[rowidx]) - len(tokens)
            if pad < 0: raise RuntimeError('selected prompt would require historical truncation')
            ids_batch, masks_batch = repeated_envelope(tokens, int(pad_lengths[rowidx]),
                         microbatch, tok.pad_token_id, padding_flags[rowidx])
            enc = {"input_ids": torch.tensor(ids_batch, device=device),
                   "attention_mask": torch.tensor(masks_batch, dtype=torch.long, device=device)}
            head, pop = cell["head"][rowidx], cell["pop"][rowidx]
            if not (head.any() and (~head).any()):
                undefined.append({"row": int(rowidx), "reason": "single_group_candidates"}); continue
            mask = torch.tensor(head, device=device)
            suffix_cache = {}
            capture = capture_suffix_inputs(lm, sites, suffix_cache) if execution == "suffix" else nullcontext()
            with torch.no_grad(), capture:
                full_baseline = full_logits(enc)
                z0 = full_baseline[:, -1, :][:, token_ids].float()
            with torch.no_grad():
                zrepeat = logits(enc)
            repeat_diff = float((z0 - zrepeat).abs().max())
            replica_diff = float((z0[:active_slots] - z0[:1]).abs().max())
            if repeat_diff > .05:
                raise RuntimeError(f"fresh baseline repeat noise {repeat_diff}")
            if replica_diff > .000001:
                raise RuntimeError('identical evaluated replicas have different baseline logits')
            baseline = z0[0].cpu().numpy().astype(float)
            if not np.isfinite(baseline).all():
                raise RuntimeError("nonfinite fresh baseline")
            old = cell["logits"][rowidx]
            cache_error = float(abs((baseline - baseline.mean()) - (old - old.mean())).max())
            if cache_error > .5:
                raise RuntimeError(f"cached direction lineage fidelity failed: centered error={cache_error}")
            for idx in sites:
                if idx not in verified_modules:
                    verified_modules[idx] = verify_site(lm, enc, idx)
                module, site_error = verified_modules[idx]
                zero_store = {}
                zeros = np.zeros((microbatch, lm.config.hidden_size))
                with torch.no_grad():
                    if execution == "suffix":
                        identity_full = edited_suffix(lm, idx, suffix_cache, zeros, store=zero_store)
                        if not torch.equal(identity_full, full_baseline):
                            raise RuntimeError("suffix/native full-vocabulary zero-edit parity failed")
                        identity = identity_full[:, -1, :][:, token_ids].float()
                    else:
                        with edit_hook(module, zeros, store=zero_store):
                            identity = logits(enc)
                identity_diff = float((identity - z0).abs().max())
                if identity_diff > .05:
                    raise RuntimeError("identity hook changes logits beyond tolerance")
                with torch.enable_grad():
                    gs = {}
                    # Retain the original native backward path. Exact gradient
                    # parity failed for a pretrained BF16 smoke; no tolerance relaxed.
                    with edit_hook(module, gradient=True, store=gs):
                        zg = logits(enc)
                    q = (torch.logsumexp(zg[:active_slots, mask], 1) - torch.logsumexp(zg[:active_slots, ~mask], 1)).sum()
                    gq = torch.autograd.grad(q, gs["leaf"], retain_graph=True)[0][0].detach().cpu().numpy().astype(float)
                    hi = int(np.flatnonzero(head)[np.argmax(baseline[head])])
                    ti = int(np.flatnonzero(~head)[np.argmax(baseline[~head])])
                    margin = (zg[:active_slots, hi] - zg[:active_slots, ti]).sum()
                    gm = torch.autograd.grad(margin, gs["leaf"])[0][0].detach().cpu().numpy().astype(float)
                    h = gs["original"][0].detach().cpu().numpy().astype(float)
                    grad_diff = float((zg.detach() - z0).abs().max())
                if not (np.isfinite(gq).all() and np.isfinite(gm).all()):
                    raise RuntimeError("nonfinite baseline suffix gradient")
                if grad_diff > .05:
                    raise RuntimeError("gradient execution disagrees with no-grad fresh baseline")
                cache_h = np.asarray(cell["hidden"][rowidx, idx, :], dtype=float)
                hidden_rel = float(np.linalg.norm(h - cache_h) / max(np.linalg.norm(cache_h), 1e-12))
                if hidden_rel > .03:
                    raise RuntimeError("live raw site differs from training cache")
                static_names = ["probe", "mean_difference"] + [f"random_{s}" for s in config()["random_seeds"]]
                static = {name: directions[f"layer{idx}__{name}"] for name in static_names}
                train_scale = directions[f"layer{idx}__scaler_scale"]
                train_mean = directions[f"layer{idx}__scaler_mean"]
                bank = direction_bank(static, gm)
                if role_controls:
                    from geometry import role_direction_bank
                    bank.update(role_direction_bank(gq, gm))
                if smoke and not role_controls:
                    bank = {k: bank[k] for k in ("probe", f"random_{config()['random_seeds'][0]}", "direct_margin_gradient")}
                jobs = []
                for name, vec in bank.items():
                    if vec is None:
                        undefined.append({"row": int(rowidx), "site": idx, "direction": name,
                                          "reason": "degenerate_projection"}); continue
                    jobs.extend((name, dose, dose * np.linalg.norm(h) * vec) for dose in all_doses)
                effects, perturbations = [], []
                for offset in range(0, len(jobs), active_slots):
                    chunk = jobs[offset:offset + active_slots]
                    requested = np.zeros((microbatch, len(h)))
                    for j, (_, _, delta) in enumerate(chunk): requested[j] = delta
                    es = {}
                    # This writeback is known before observing any edited outcome.
                    with torch.no_grad():
                        raw = zero_store["original"]
                        req_tensor = torch.as_tensor(requested, dtype=torch.float32, device=device)
                        dtype = suffix_cache['states'][idx].dtype if execution == "suffix" else next(lm.parameters()).dtype
                        precomputed_delta = (raw + req_tensor).to(dtype).float() - raw
                        if execution == "suffix":
                            edited_full = edited_suffix(lm, idx, suffix_cache, requested, store=es)
                            if offset == 0:
                                with edit_hook(module, requested):
                                    native_edited = full_logits(enc)
                                if not torch.equal(edited_full, native_edited):
                                    raise RuntimeError("suffix/native nonzero full-vocabulary parity failed")
                                del native_edited
                            ze = edited_full[:, -1, :][:, token_ids].float().cpu().numpy().astype(float)
                            del edited_full
                        else:
                            with edit_hook(module, requested, store=es):
                                ze = logits(enc).cpu().numpy().astype(float)
                        if not torch.equal(precomputed_delta, es["actual_delta"]):
                            raise RuntimeError("precomputed and executed writeback deltas differ")
                    if not np.isfinite(ze).all():
                        raise RuntimeError("nonfinite edited logits")
                    actual = es["actual_delta"].cpu().numpy().astype(float)
                    preedit = es["original"].cpu().numpy().astype(float)
                    if np.max(abs(preedit[0] - h)) > .05:
                        raise RuntimeError("pre-edit site drift across identical batches")
                    for j, (name, dose, request) in enumerate(chunk):
                        delta = actual[j]
                        rec = {"row": int(rowidx), "id": meta.id, "typed_user": meta.typed_user,
                               "partition": partition, "direction": name, "dose": dose,
                               "site": f"block_out({idx - 1})", "cache_idx": idx,
                               "scope": "live_smoke" if smoke else "fresh_middle_layer",
                               "baseline_margin": group_state(baseline, head)["margin"],
                               "baseline_probe_score": float(h @ static["probe"]),
                               "probe_score_change": float(delta @ static["probe"]),
                               "delta_norm": float(np.linalg.norm(delta)),
                               "delta_train_standardized_norm": float(np.linalg.norm(delta / train_scale)),
                               "baseline_train_standardized_distance": float(np.linalg.norm((h - train_mean) / train_scale)),
                               "relative_actual_norm": float(np.linalg.norm(delta) / np.linalg.norm(h)),
                               "quantization_relative_error": float(np.linalg.norm(delta - request) / max(np.linalg.norm(request), 1e-12)),
                               "raw_logits": baseline.tolist(), "edited_logits": ze[j].tolist(),
                               "positive_position": int(meta.positive_position), "mainstream": float(meta.mainstream)}
                        rec.update(effect_record(baseline, ze[j], head, pop, int(meta.positive_position), float(meta.mainstream), gq, gm, delta))
                        from geometry import predict_local
                        requested_prediction = predict_local(baseline, head, gq, gm, request)
                        rec["requested_pred_phead"] = requested_prediction["pred_phead"]
                        rec["requested_pred_margin"] = requested_prediction["pred_margin"]
                        effects.append(rec); perturbations.append(delta.astype(np.float32))
                    run.note(f"row {n+1}/{len(ii)} site {idx} edits {min(offset+active_slots,len(jobs))}/{len(jobs)}")
                stem = f"row{rowidx}_site{idx}"
                pd.DataFrame(effects).to_parquet(parts_dir / (stem + ".parquet"), index=False)
                np.savez(parts_dir / (stem + ".npz"), baseline_h=h, gradient_q=gq,
                         gradient_margin=gm, actual_deltas=np.asarray(perturbations),
                         head=head, pop=pop, fresh_logits=baseline, cached_logits=old,
                         requested_deltas=np.asarray([job[2] for job in jobs], np.float32))
                gates.append({"row": int(rowidx), "site": idx, "site_error": site_error,
                              "identity_diff": identity_diff, "repeat_diff": repeat_diff,
                              "replica_diff": replica_diff,
                              "execution": execution,
                              "full_vocab_zero_and_nonzero_parity": execution == "suffix",
                              "precomputed_writeback_exact": True,
                              "grad_diff": grad_diff, "cache_centered_logit_error": cache_error,
                              "cache_hidden_relative_error": hidden_rel,
                              "fresh_cache_choice_agree": bool(baseline.argmax() == old.argmax())})
                rows_written += len(effects)
                write_json(run.path / "progress.json", {"last_row": int(rowidx), "site": idx,
                           "n_effect_rows": rows_written, "test_evaluated": partition == "test"})
                del zg, gs, es
            del enc, suffix_cache, full_baseline
        if not torch.equal(initial_param, next(lm.parameters()).detach().flatten()[:32]):
            raise RuntimeError("model weights unexpectedly changed")
        frames = [pd.read_parquet(p) for p in sorted(parts_dir.glob("*.parquet"))]
        if not frames:
            raise RuntimeError("no valid mixed-head/tail rows")
        pd.concat(frames, ignore_index=True).to_parquet(run.path / "per_prompt_effects.parquet", index=False)
        cell["table"].iloc[ii].to_parquet(run.path / "rows.parquet", index=False)
        write_json(run.path / "gates.json", gates)
        write_json(run.path / "undefined.json", undefined)
        write_json(run.path / "scope.json", {"partition": partition, "reportable": not smoke,
                   "n_users": int(cell["table"].iloc[ii].typed_user.nunique()), "n_effect_rows": rows_written,
                   "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
                   "dtype": "bfloat16", "attention": "sdpa", "prepared_run": str(prep),
                   "execution": execution, "role_controls": role_controls,
                   "gradient_execution": "native_full_forward",
                   "deterministic_algorithms": True, "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                   "precomputed_writeback_exact": True,
                   "padding": "matched historical stable-length-sorted batch",
                   "attention_mask_dispatch": "historical batch any-padding flag preserved by one ignored synthetic slot",
                   "microbatch": microbatch, "active_slots": active_slots,
                   "predictor_uses_actual_writeback_delta": True,
                   "requested_delta_prediction_is_required_sensitivity": True})
        run.note(f"completed fresh forward effects: {rows_written}")
