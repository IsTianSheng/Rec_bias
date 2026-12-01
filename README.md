# Auditing and steering popularity bias in LLM-based recommendation: From candidate scores to free-form replies

Code repository for the paper **“Auditing and steering popularity bias in LLM-based recommendation: From candidate scores to free-form replies.”**

It contains the activation-steering implementation, the experiment pipelines for every study stage, and the aggregation and audit code used for the reported analyses. Model weights, source datasets, and the prompt-level numerical exports are **not** redistributed here — see [What is not included](#what-is-not-included).

---

## What the code does

The paper separates three quantities that a recommendation interface can report for the same prompt:

| Quantity | Definition | Where it is computed |
| --- | --- | --- |
| **Group allocation** | Total candidate probability on the popular vs. less-popular group | `source/code/geometry.py`, `analysis/recompute.py` |
| **Item choice** | Which candidate occupies the argmax | `source/code/live.py`, `source/engineering/` |
| **Expressed choice** | Which item the model names in a free-form reply | `source/extensions/conditions_generation_v5/` |

The intervention is a **bounded edit to the residual stream at a fixed transformer layer**. Each update is computed from the gradients of two quantities defined on the same candidate scores — the popularity-group log-odds and the margin between the strongest candidates of the two groups — combined by a pseudoinverse step under a relative norm cap. The controller therefore targets *allocation-preserving choice control*: switch the winning item's popularity group while keeping total head-group probability within one percentage point of its baseline value.

Two auxiliary components support the audit:

- **Outcome prediction.** `source/extensions/independent_k20_v7/` fits matched-capacity predictors that forecast strict success from the initial scores plus a geometric feature (the fraction of margin sensitivity retained at constant allocation).
- **Free-form replies.** `source/extensions/conditions_generation_v5/` generates and parses answers, so score-level and reply-level choices can be compared on identical prompts.

Study scope: ML-1M and Amazon Beauty for the main controllability study, ML-25M and Steam for external validation, Qwen3-8B and Llama-3.1-8B-Instruct, 20 labeled candidates, with K10/prefill interface variants and a separate MovieLens-25M K20 replication cohort.

---

## Repository layout

| Path | Role |
| --- | --- |
| `source/code/` | Intervention core: configuration and fixture hashing (`common.py`), candidate/history I/O (`dataio.py`), group state and direction bank (`geometry.py`), hooked forwards and genuine suffix gradients (`live.py`), suffix execution (`suffix_execution.py`). |
| `source/engineering/` | Controller mathematics (`controller_math.py`) and the endpoint controller runner. |
| `source/extensions/controllability_v2/` | Main controllability study: calibration, dose grid, directional rotation, random-group control, cross-layer transfer, final evaluation. |
| `source/extensions/external_validation_v3/` | External validation on ML-25M and Steam, with committed-checkpoint verification and audit watch. |
| `source/extensions/interface_scale_v4/` | Interface and candidate-scale 2×2 extension (K20→K10, assistant prefill→generation start). |
| `source/extensions/conditions_generation_v5/` | Free-form answer generation, answer parsing, and frozen-predictor condition transfer. |
| `source/extensions/independent_k20_v7/` | Independent K20 validation on MovieLens-25M, including the frozen BASE/AUG predictors. |
| `source/manuscript_analysis/`, `source/manuscript_research/` | The code that produced the paper's analyses and result figures, including the crossed label/order experiment. |
| `source/protocol/` | Frozen pilot protocol constants (`study_v1.json`). |
| `source/dataset_manifests/` | Dataset manifest and attrition records documenting the prepared inputs. |
| `source/archived_analysis/` | Archived aggregate reports kept as reference values for independent recomputation. |
| `source/checkout/` | Original-layout source: the study tree (`research_geometry_decision_v1/{code,engineering,extensions,protocol,offline,scheduling,tests}`) plus upstream corpus-preparation and shared-package code inherited from the earlier revision lineage. See `source/checkout/README.md`. |
| `analysis/` | Portable recomputation and audit scripts (CPU only). |
| `build/` | Host-specific scripts used once to assemble the numerical release from the original checkouts. |
| `provenance/` | SHA-256 manifests for the source checkout and exported records. |
| `data/`, `results/` | Empty placeholders for the numerical exports and recomputed outputs. They are distributed separately. |

`source/checkout/research_geometry_decision_v1/manuscript/` is kept as an empty directory tree; manuscript sources are not part of this repository.

---

## Requirements

- **Python 3.12**
- CPU analysis: `python -m pip install -r requirements-reanalysis.txt` (NumPy, pandas, SciPy, PyArrow, scikit-learn, joblib)
- Figure rendering: `python -m pip install -r requirements-figures.txt` (Matplotlib)
- **GPU experiments**: PyTorch + Transformers with the local model weights. The exact rungs, seeds, norm caps and per-stage settings are recorded in each extension's `PLAN.md` and in the frozen release manifests; the historical environment assumed a Linux host with the models mounted under `/gemini/data-1`.

The frozen scripts use absolute paths from the original machine (for example `/gemini/code/research/rec_bias/LatentSteer/...`). Set these to your own checkout before running, or invoke the entry points from inside each extension directory.

---

## Running the experiments

Each extension is a resumable, foreground queue. Completed prompt checkpoints are verified before reuse, and unfinished contexts are rerun:

```bash
cd source/extensions/controllability_v2 && bash run.sh    # main controllability study
cd source/extensions/external_validation_v3 && bash run.sh
cd source/extensions/interface_scale_v4 && bash run.sh
cd source/extensions/conditions_generation_v5 && bash run.sh
cd source/extensions/independent_k20_v7 && bash run.sh
```

Stage order matters: `controllability_v2` produces the frozen calibration artifacts and predictors used downstream; `external_validation_v3` follows it; `interface_scale_v4` and `conditions_generation_v5` reuse the frozen releases; `independent_k20_v7` is a self-contained replication cohort.

Scientific-hygiene conventions used throughout:

- candidate construction is fixed across policies, and relevance is reported alongside every switch;
- the test split stays locked until calibration, predictor, dose and penalty choices are frozen (`--unlock-test`);
- final results are never used to retune the current version;
- every prompt/site/group checkpoint is committed atomically with a hash, and an independent audit process rebuilds endpoints before results are accepted.

---

## Analysis and audit

The `analysis/` scripts recompute the reported numeric tables from the exported prompt records and check displayed values, K20 sensitivity, rotation effects, predictor intervals, crossed label/order contrasts, and release hashes:

```bash
python analysis/recompute.py
python analysis/recompute_mechanism.py
python analysis/recompute_directional.py
python analysis/recompute_followup_intervals.py
python analysis/recompute_crossed.py
python analysis/verify_checkpoint_exports.py
python analysis/verify_frozen_source.py
python analysis/verify_manuscript.py
python analysis/verify_supplement.py
python analysis/render_figures.py
```

These read files under `data/` and write to `results/`. Both directories are empty in this repository; supply the exported records to run the audits.

---

## What is not included

- **Prompt-level numerical exports** (`data/endpoint_records/`, `data/derived/`, the crossed-record file) and **recomputed tables** (`results/`) — archived separately by the authors.
- **Manuscript sources**, LaTeX, figures and Word deliverables.
- **Model weights, tokenizers, and source datasets** (MovieLens-1M, MovieLens-25M, Amazon Beauty, Steam), which remain subject to their own licences. The prepared inputs, their manifests and the frozen dataset attrition records are documented under `source/dataset_manifests/`.
- **Original experiment checkpoints** (the full run outputs behind the exports).

A fresh GPU rerun therefore requires the original datasets and their prepared inputs, the exact model weights and tokenizers, and a machine configuration matching the frozen manifests.

---

## Provenance

`provenance/` records the SHA-256 of every file in the source checkout, the original path and digest of each copied experiment file, and the hashes of the released exports. Each exported endpoint record carries the digest of its source checkpoint, so the extraction link can be verified whenever the original archive is available. Those digests document what was run; they cannot by themselves establish that inference happened exactly as recorded without the original files and weights.

---

## License

The source code is released under the MIT License; see `source/checkout/LICENSE`. The license text retains the working title used when the license was added. Add a repository-level `LICENSE` with the final paper title before publishing, and confirm redistribution terms for any corpus- or model-derived files.

## Citation

```bibtex
@article{latentsteer_popularity_bias,
  title  = {Auditing and steering popularity bias in {LLM}-based recommendation:
            From candidate scores to free-form replies},
  author = {{The Authors}},
  year   = {2026},
  note   = {Code repository}
}
```

Replace the author list and venue with the final publication details.
