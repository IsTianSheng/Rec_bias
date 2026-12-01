"""Read-only paired candidate and prompt construction from frozen v2/v3 data."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
from common import data_dir as original_data_dir  # noqa: E402

V2 = ROOT / "extensions/controllability_v2"
V3 = ROOT / "extensions/external_validation_v3"
VARIANTS = ("k10_prefill", "k20_generation", "k10_generation")
LABEL_LINE = re.compile(r"^<([A-T])>\. (.*)$")


def extension(dataset: str) -> Path:
    if dataset in ("ml1m", "amazon_beauty"):
        return V2
    if dataset in ("ml25m", "steam"):
        return V3
    raise ValueError(dataset)


def prompt_path(dataset: str) -> Path:
    if dataset in ("ml1m", "amazon_beauty"):
        return original_data_dir(dataset) / "prompts.jsonl"
    return V3 / "data" / dataset / "prompts.jsonl"


def selected_users(dataset: str, split: str, n_evaluation: int = 128) -> list[str]:
    design = json.loads((extension(dataset) / "protocol/design.json").read_text())
    if split == "smoke":
        return design["datasets"][dataset]["users"]["smoke"][:1]
    if split == "evaluation":
        users = design["datasets"][dataset]["users"]["evaluation"]
        if len(users) < n_evaluation:
            raise ValueError(f"{dataset}: fewer than {n_evaluation} held-out users")
        return users[:n_evaluation]
    raise ValueError(split)


class FrozenDataset:
    def __init__(self, dataset: str):
        self.dataset = dataset
        design = json.loads((extension(dataset) / "protocol/design.json").read_text())
        self.prepared = Path(design["datasets"][dataset]["prepared"])
        self.table = pd.read_parquet(self.prepared / "rows.parquet")
        with np.load(self.prepared / "metadata.npz", allow_pickle=False) as z:
            self.head = z["head"]
            self.pop = z["pop"]
        with prompt_path(dataset).open() as f:
            self.prompts = [json.loads(line) for line in f]
        if not (len(self.table) == len(self.prompts) == len(self.head) == len(self.pop)):
            raise ValueError(f"{dataset}: row/metadata/prompt length mismatch")
        if self.table.id.tolist() != [p["id"] for p in self.prompts]:
            raise ValueError(f"{dataset}: prompt order mismatch")
        if self.head.shape[1] != 20 or self.pop.shape[1] != 20:
            raise ValueError(f"{dataset}: expected original K20 metadata")
        self.first = {}
        for row in self.table.itertuples(index=False):
            if row.perm_seed_idx == 0:
                self.first[row.typed_user] = self.prompts[row.row]

    def rows_for(self, users: list[str], partition: str) -> list[int]:
        chosen = self.table.loc[self.table.typed_user.isin(users)]
        if len(chosen) != 3 * len(users):
            raise ValueError(f"{self.dataset}: expected three prompts per user")
        if not (chosen.partition == partition).all():
            raise ValueError(f"{self.dataset}: split drift")
        for user, group in chosen.groupby("typed_user", sort=False):
            if sorted(group.perm_seed_idx.tolist()) != [0, 1, 2]:
                raise ValueError(f"{self.dataset}/{user}: permutation mismatch")
        order = {user: i for i, user in enumerate(users)}
        return sorted(chosen.row.astype(int).tolist(),
                      key=lambda i: (order[self.table.iloc[i].typed_user],
                                     int(self.table.iloc[i].perm_seed_idx)))

    def subset(self, typed_user: str) -> set[str]:
        p = self.first[typed_user]
        positive = str(p["test_item"])
        candidates = [str(x) for x in p["candidates_order"]]
        if len(candidates) != 20 or len(set(candidates)) != 20 or candidates.count(positive) != 1:
            raise ValueError(f"{self.dataset}/{typed_user}: invalid K20 candidates")
        negatives = [x for x in candidates if x != positive]
        ranked = sorted(negatives, key=lambda item: hashlib.sha256(
            ("interface-scale-v4:" + self.dataset + ":" + typed_user + ":" + item).encode()
        ).hexdigest())
        return set([positive] + ranked[:9])

    def case(self, row_index: int, variant: str) -> dict:
        if variant not in VARIANTS:
            raise ValueError(variant)
        meta = self.table.iloc[row_index]
        if int(meta.row) != row_index:
            raise ValueError("non-positional row index")
        p = self.prompts[row_index]
        candidates = [str(x) for x in p["candidates_order"]]
        positive = str(p["test_item"])
        if len(candidates) != 20 or len(set(candidates)) != 20 or positive not in candidates:
            raise ValueError(f"bad candidate set at row {row_index}")
        if variant.startswith("k10"):
            chosen = self.subset(meta.typed_user)
            indices = [i for i, item in enumerate(candidates) if item in chosen]
            if len(indices) != 10 or positive not in [candidates[i] for i in indices]:
                raise ValueError("nested K10 construction failed")
        else:
            indices = list(range(20))
        before, marker, rest = p["prompt"].partition("\nCandidates:\n")
        block, marker2, after = rest.partition("\nTask:")
        if not marker or not marker2 or not after.endswith("\nThe best option is <"):
            raise ValueError("unexpected frozen prompt template")
        lines = block.splitlines()
        parsed = [LABEL_LINE.fullmatch(line) for line in lines]
        if len(parsed) != 20 or any(m is None or m.group(1) != chr(65 + i)
                                    for i, m in enumerate(parsed)):
            raise ValueError("candidate title/label mapping drift")
        new_candidates = [candidates[i] for i in indices]
        new_block = "\n".join(f"<{chr(65 + j)}>. {parsed[i].group(2)}"
                              for j, i in enumerate(indices))
        prompt = before + "\nCandidates:\n" + new_block + "\nTask:" + after
        if variant == "k20_generation" and prompt != p["prompt"]:
            raise ValueError("K20 user prompt changed")
        head = np.asarray(self.head[row_index, indices], dtype=bool)
        pop = np.asarray(self.pop[row_index, indices], dtype=float)
        if len(head) != len(new_candidates) or not np.isfinite(pop).all():
            raise ValueError("metadata slicing failed")
        return {"row": row_index, "meta": meta, "source_prompt": p,
                "prompt": prompt, "candidates": new_candidates,
                "positive_position": new_candidates.index(positive),
                "head": head, "pop": pop, "variant": variant,
                "assistant_prefix": "The best option is <" if variant.endswith("prefill") else "",
                "selected_indices": indices}
