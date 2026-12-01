"""Pre-edit features, controls, and per-prompt endpoints (stable ties)."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp, softmax


def historical_bf16_round(values):
    """Match the cached output-head dtype; keep fp64 logits for diagnostics."""
    import torch
    return torch.from_numpy(np.asarray(values).copy()).to(torch.bfloat16).float().numpy().astype(float)


def threshold_head_prediction(pred_margin, baseline_head):
    """First-order active-pair rule; zero retains baseline category (diagnostic).

    Exact winner reconstruction at ties needs full candidate-level slopes;
    the approximation and its errors must be reported rather than hidden.
    """
    m = np.asarray(pred_margin, float)
    if not np.isfinite(m).all():
        raise ValueError("nonfinite predicted margin")
    return np.where(m > 0, 1., np.where(m < 0, 0., baseline_head))


def unit(x, tol=1e-10):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite direction")
    n = np.linalg.norm(x)
    return None if n <= tol else x / n


def orthogonal_component(v, normal):
    n = unit(normal)
    if n is None:
        return None
    return unit(v - np.dot(v, n) * n)


def group_state(logits, head):
    z, h = np.asarray(logits, float), np.asarray(head, bool)
    if not (h.any() and (~h).any()):
        return None
    hi, ti = np.flatnonzero(h), np.flatnonzero(~h)
    a, b = int(hi[np.argmax(z[hi])]), int(ti[np.argmax(z[ti])])
    return {"q": float(logsumexp(z[h]) - logsumexp(z[~h])),
            "margin": float(z[a] - z[b]), "head_winner": a, "tail_winner": b,
            "head_choice": bool(h[np.argmax(z)])}


def readout_gradients(z, head, weights):
    """Exact gradients for post-final-norm affine readout; not a suffix proxy."""
    state = group_state(z, head)
    if state is None:
        return None
    gq = softmax(z[head]) @ weights[head] - softmax(z[~head]) @ weights[~head]
    gm = weights[state["head_winner"]] - weights[state["tail_winner"]]
    return gq, gm


def direction_bank(static, gmargin):
    bank = {k: unit(v) for k, v in static.items()}
    probe = bank["probe"]
    bank["direct_margin_gradient"] = unit(gmargin)
    bank["probe_null_behavior"] = orthogonal_component(gmargin, probe)
    bank["behavior_null_probe"] = orthogonal_component(probe, gmargin)
    return bank


def projected_role(v, normal):
    """Zero normal imposes no constraint; zero surviving direction is unavailable."""
    n = unit(normal)
    return unit(v) if n is None else unit(v - np.dot(v, n) * n)


def role_direction_bank(gq, gm):
    concentration = np.asarray(gm) - np.asarray(gq)
    return {'direct_mass_gradient': unit(gq),
            'allocation_only': projected_role(gq, concentration),
            'concentration_only': projected_role(concentration, gq),
            'choice_neutral_mass': projected_role(gq, gm)}


def predict_local(z, head, gq, gm, delta):
    s = group_state(z, head)
    return {"pred_phead": float(expit(s["q"] + np.dot(gq, delta))),
            "pred_margin": float(s["margin"] + np.dot(gm, delta)),
            "q_slope": float(np.dot(gq, delta)),
            "margin_slope": float(np.dot(gm, delta))}


def endpoints(logits, head, pop, positive, mainstream):
    z = np.asarray(logits, dtype=float)
    p = softmax(z)
    order = np.argsort(-z, kind="stable")
    pred = int(order[0])
    rank = int(np.flatnonzero(order == positive)[0]) + 1
    return {"phead": float(p[head].sum()), "head_choice": int(head[pred]),
            "chosen_logpop": float(pop[pred]), "hit1": int(pred == positive),
            "recall10": int(rank <= 10),
            "ndcg10": float(1 / np.log2(rank + 1)) if rank <= 10 else 0.0,
            "headratio10": float(head[order[:10]].mean()),
            "history_calibration": float(abs(pop[order[:10]].mean() - mainstream)),
            "predicted_slot": pred, "positive_rank": rank}


def effect_record(z, edited, head, pop, positive, mainstream, gq, gm, delta):
    before = endpoints(z, head, pop, positive, mainstream)
    after = endpoints(edited, head, pop, positive, mainstream)
    result = {"base_" + k: v for k, v in before.items()}
    result.update({"edit_" + k: v for k, v in after.items()})
    result.update({"delta_" + k: after[k] - before[k] for k in before
                   if k not in ("predicted_slot", "positive_rank")})
    result.update(predict_local(z, head, gq, gm, delta))
    p, pe = softmax(z), softmax(edited)
    result.update({"flip": int(before["predicted_slot"] != after["predicted_slot"]),
                   "group_flip": int(before["head_choice"] != after["head_choice"]),
                   "kl_edited_vs_base": float(np.dot(pe, np.log(np.maximum(pe, 1e-300)) -
                                                     np.log(np.maximum(p, 1e-300))))})
    return result


def cluster_mean_ci(values, users, draws=10000, seed=401, alpha=.05):
    """Positive means the caller's signed effect is positive; no tail 'p' is returned.

    Same user multiplicities must be shared by paired methods before calling.
    This function resamples user means, preserving all rows/arms within a user.
    """
    import pandas as pd
    means = pd.DataFrame({"value": values, "user": users}).groupby("user").value.mean().to_numpy()
    if len(means) < 2 or not np.isfinite(means).all():
        raise ValueError("at least two finite user means required")
    rng = np.random.default_rng(seed)
    boot = []
    for start in range(0, draws, 128):
        idx = rng.integers(0, len(means), size=(min(128, draws - start), len(means)))
        boot.extend(means[idx].mean(1).tolist())
    return {"point": float(means.mean()), "ci": np.quantile(boot, [alpha / 2, 1 - alpha / 2]).tolist(),
            "coverage": 1 - alpha, "n_users": len(means), "B": draws, "seed": seed}
