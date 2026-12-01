"""Synthetic K10/K20 controller and independent auditor fixture; no GPU evidence."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp, softmax

from data import FrozenDataset, selected_users, ROOT
from audit_results import METHODS, check_payload
from run_context import CONTROL, CHOICES

sys.path[:0] = [str(ROOT / "extensions/external_validation_v3/code"), str(ROOT / "code")]
from experiment import context  # noqa: E402
from geometry import group_state, readout_gradients  # noqa: E402


class SyntheticEngine:
    def __init__(self, head):
        self.head = head
        self.h = np.array([50., 40.])
        self.hn = float(np.linalg.norm(self.h))
        self.weights = np.random.default_rng(42).normal(size=(len(head), 2))
        self.baseline = np.linspace(-0.2, 0.2, len(head))
        self.suffix_calls = self.native_calls = self.backward_calls = 0

    def evaluate(self, request, budget, gradient):
        actual = np.asarray(request, float)
        if np.linalg.norm(actual) > budget * self.hn + 1e-6:
            raise ValueError("synthetic budget exceeded")
        logits = self.baseline + self.weights @ actual
        state = group_state(logits, self.head)
        gq, gm = readout_gradients(logits, self.head, self.weights)
        self.suffix_calls += 1
        return {"request": actual, "actual": actual, "z": logits, "state": state,
                "gq": gq if gradient else None, "gm": gm if gradient else None,
                "label_mass": 1., "full_head_mass": float(softmax(logits)[self.head].sum()),
                "top_is_label": True, "top_label_head": bool(self.head[np.argmax(logits)]),
                "log_normalizer": float(logsumexp(logits)), "shrinks": 0}

    def audit(self, result):
        self.native_calls += 1

    def audit_gradients(self, zero):
        self.native_calls += 1


def main():
    source = FrozenDataset("ml25m")
    row = source.rows_for(selected_users("ml25m", "smoke"), "development")[0]
    for variant in ("k10_prefill", "k20_generation"):
        case = source.case(row, variant)
        engine = SyntheticEngine(case["head"])
        meta = SimpleNamespace(positive_position=case["positive_position"],
                               mainstream=float(case["meta"].mainstream))
        result, _ = context(engine, meta, case["pop"], case["head"], CONTROL,
                            "primary", False, False, CHOICES)
        result.update(undefined=False, candidates=case["candidates"],
                      pop=case["pop"].tolist(),
                      positive_position=case["positive_position"],
                      rendered_prompt="synthetic fixture", input_ids=[1])
        if {x["method"] for x in result["outcomes"]} != METHODS:
            raise ValueError("method grid changed")
        if check_payload(result, case) != 5:
            raise ValueError("independent audit failed")
        print(f"PASS synthetic {variant}: K={len(case['head'])}, five methods")


if __name__ == "__main__":
    main()
