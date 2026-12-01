"""Read the actual frozen main chain; no prompt rebuilding or remote access."""
from __future__ import annotations

import hashlib
import json
import struct
import zipfile

import numpy as np
import pandas as pd

from common import cache_path, config, data_dir, model_dir, sha


def mmap_npz_member(path, name):
    """Map a ZIP_STORED .npy without copying a multi-GB hidden-state cache."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name + ".npy")
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("compressed cache requires an explicitly managed extraction")
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        header = f.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError("invalid local ZIP header")
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        f.seek(name_len + extra_len, 1)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError(f"unsupported NPY version {version}")
        if dtype.hasobject:
            raise ValueError("object cache forbidden")
        offset = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape,
                     offset=offset, order="F" if fortran else "C")


def split_users(users, dataset):
    """Reproduce historical 70/15/15 user split; subdivide val by hash."""
    keys = [str(u) for u in users]
    unique = sorted(set(keys), key=int) if dataset == "ml1m" else sorted(set(keys))
    np.random.RandomState(config()["split_seed"]).shuffle(unique)
    a, b = int(.7 * len(unique)), int(.15 * len(unique))
    tr, va = set(unique[:a]), set(unique[a:a + b])
    result = []
    for u in keys:
        if u in tr:
            result.append("train")
        elif u in va:
            bit = int(hashlib.sha256(f"geometry-val:{dataset}:{u}".encode()).hexdigest(), 16) % 2
            result.append("development" if bit == 0 else "qualification")
        else:
            result.append("test")
    return np.asarray(result)


def load_cell(dataset, model, run=None, check_hidden=False):
    d = data_dir(dataset)
    manifest = json.loads((d / "prompt_manifest.json").read_text())
    if sha(d / "prompts.jsonl") != manifest["prompts_sha256"]:
        raise ValueError("prompt file SHA mismatch")
    for name in ("popularity_train", "users_trainonly"):
        if sha(d / (name + ".parquet")) != manifest[name + "_sha256"]:
            raise ValueError(f"{name} SHA mismatch")
    rows = [json.loads(line) for line in (d / "prompts.jsonl").read_text().splitlines() if line]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prompt IDs")
    ids_sha = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    with np.load(cache_path(dataset, model), allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        logits = z["letter_logits"].astype(np.float64)
    hidden = mmap_npz_member(cache_path(dataset, model), "hidden")
    if (meta["sample_ids_sha256"] != ids_sha or manifest["sample_ids_sha256"] != ids_sha
            or meta["corpus_prompt_sha256"] != manifest["prompts_sha256"]):
        raise ValueError("cache/prompt row lineage mismatch")
    if meta["model_tag"] != model or meta["dataset"] != dataset:
        raise ValueError("wrong model or dataset")
    if sha(model_dir(model) / "config.json") != meta["model_config_sha256"]:
        raise ValueError("local model config differs from cache extraction")
    if hidden.shape[0] != len(rows) or logits.shape != (len(rows), 20):
        raise ValueError("cache shape mismatch")
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite baseline logits")
    if check_hidden:
        for start in range(0, len(rows), 256):
            if not np.isfinite(hidden[start:start + 256]).all():
                raise ValueError("nonfinite hidden cache")
            if run and start % 2048 == 0:
                run.note(f"finite cache check {start}/{len(rows)}")
    pop = pd.read_parquet(d / "popularity_train.parquet")
    user = pd.read_parquet(d / "users_trainonly.parquet")
    if pop.item_id.duplicated().any() or user.user_id.duplicated().any():
        raise ValueError("duplicate item/user metadata")
    key = int if dataset == "ml1m" else str
    stats = {key(r.item_id): (bool(r.is_head20), float(r.DatasetPop)) for r in pop.itertuples()}
    users = {key(r.user_id): float(r.user_mainstream) for r in user.itertuples()}
    heads, pops, out = [], [], []
    for i, row in enumerate(rows):
        if hashlib.sha256(row["prompt"].encode()).hexdigest() != row["prompt_sha256"]:
            raise ValueError(f"per-prompt hash mismatch {i}")
        cand = [key(x) for x in row["candidates_order"]]
        if len(cand) != 20 or len(set(cand)) != 20:
            raise ValueError("nonunique candidates")
        pos = row["positive_position"]
        if not 0 <= pos < 20 or cand[pos] != key(row["test_item"]):
            raise ValueError("positive misalignment")
        values = [stats[c] for c in cand]  # missing lookup raises; never filled as tail
        heads.append([v[0] for v in values]); pops.append([v[1] for v in values])
        out.append({"row": i, "id": row["id"], "user_id": key(row["user_id"]),
                    "typed_user": f"{dataset}:{type(key(row['user_id'])).__name__}:{row['user_id']}",
                    "positive_position": pos, "mainstream": users[key(row["user_id"])],
                    "perm_seed_idx": row["perm_seed_idx"]})
    table = pd.DataFrame(out)
    table["partition"] = split_users(table.user_id.tolist(), dataset)
    if table.groupby("typed_user").partition.nunique().max() != 1:
        raise ValueError("user split overlap")
    h, p = np.asarray(heads, bool), np.asarray(pops, float)
    if not np.isfinite(p).all() or not np.isfinite(table.mainstream).all():
        raise ValueError("nonfinite population metadata")
    return {"rows": rows, "table": table, "head": h, "pop": p,
            "logits": logits, "hidden": hidden, "meta": meta}


def select_rows(table, partition, max_users):
    sub = table[table.partition == partition]
    users = sorted(sub.typed_user.unique(), key=lambda u: hashlib.sha256(
        ("geometry-order:" + u).encode()).hexdigest())
    selected = users[:max_users] if max_users else users
    return sub[sub.typed_user.isin(selected)].row.to_numpy(int)


def historical_pad_lengths(lengths, batch_size, max_length=2048):
    """Reproduce stable-length-sort extraction padding in original row order."""
    lengths = np.asarray(lengths, dtype=int)
    if batch_size < 1 or (lengths < 1).any():
        raise ValueError('invalid extraction lengths/batch size')
    order = np.argsort(lengths, kind='stable')
    result = np.empty(len(lengths), dtype=int)
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        result[rows] = min(int(lengths[rows].max()), max_length)
    return result


def historical_padding_flags(lengths, batch_size, max_length=2048):
    """HF may dispatch a different attention kernel when any batch row pads."""
    lengths = np.asarray(lengths, int)
    pads = historical_pad_lengths(lengths, batch_size, max_length)
    order = np.argsort(lengths, kind='stable')
    flags = np.zeros(len(lengths), dtype=bool)
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        flags[rows] = np.any(np.minimum(lengths[rows], max_length) < pads[rows])
    return flags


def repeated_envelope(tokens, pad_length, batch_size, pad_token, had_padding):
    """Reserve one ignored synthetic row to match original global mask dispatch.

    The final row is never an evaluated user, a control, or a predictor sample.
    No other cohort's text/labels are introduced. All measured replicas keep
    exactly the same complete token sequence and attention mask.
    """
    if batch_size < 2 or pad_length < len(tokens):
        raise ValueError('bad repeated inference envelope')
    pad = pad_length - len(tokens)
    ids = [[pad_token] * pad + list(tokens) for _ in range(batch_size)]
    masks = [[0] * pad + [1] * len(tokens) for _ in range(batch_size)]
    if had_padding and pad == 0:
        ids[-1][0] = pad_token
        masks[-1][0] = 0
    if any(v == 0 for row in masks for v in row) != bool(had_padding):
        raise ValueError('historical global padding dispatch was not preserved')
    return ids, masks
