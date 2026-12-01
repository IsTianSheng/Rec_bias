# Auditing and steering popularity bias in LLM-based recommendation: From candidate scores to free-form replies

Code repository for the paper **"Auditing and steering popularity bias in LLM-based recommendation: From candidate scores to free-form replies."**

The repository contains the activation-steering implementation, the experiment pipeline of every study stage, the manuscript analysis code, and the numerical audit scripts. Model weights, source datasets, prompt-level numerical exports, and manuscript sources are **not** redistributed here — see [What is not included](#what-is-not-included).

---

## What the code does

The paper separates three quantities that a recommendation interface can report for the same prompt:

| Quantity | Definition | Where it is computed |
| --- | --- | --- |
| **Group allocation** | Total candidate probability on the popular vs. less-popular group | `source/code/geometry.py`, `analysis/recompute.py` |
| **Item choice** | Which candidate occupies the argmax | `source/code/live.py`, `source/engineering/` |
| **Expressed choice** | Which item the model names in a free-form reply | `source/extensions/conditions_generation_v5/` |

The intervention is a **bounded edit to the residual stream at a fixed transformer layer**. Each update is computed from the gradients of two quantities defined on the same candidate scores — the popularity-group log-odds and the margin between the strongest candidates of the two groups — combined by a pseudoinverse step under a relative norm cap. The controller targets *allocation-preserving choice control*: switch the winning item's popularity group while keeping total head-group probability within one percentage point of its baseline value.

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
| `source/extensions/controllability_v2/` | Main controllability study: calibration, dose grid, directional rotation, random-group control, cross-layer transfer, final evaluation; frozen calibration models. |
| `source/extensions/external_validation_v3/` | External validation on ML-25M and Steam: committed-checkpoint verification, audit watch, frozen calibration models. |
| `source/extensions/interface_scale_v4/` | Interface and candidate-scale 2×2 extension (K20→K10, assistant prefill→generation start). |
| `source/extensions/conditions_generation_v5/` | Free-form answer generation, answer parsing, and frozen-predictor condition transfer. |
| `source/extensions/independent_k20_v7/` | Independent K20 validation on MovieLens-25M, including the frozen BASE/AUG predictors. |
| `source/manuscript_analysis/` | Code that built the manuscript evidence from frozen checkpoints (`analyze_frozen.py`, `build_evidence.py`, `build_reanalysis.py`). |
| `source/manuscript_research/` | The crossed label/order experiment and the result-figure drawing scripts. |
| `source/protocol/` | Frozen pilot protocol constants (`study_v1.json`). |
| `source/dataset_manifests/` | Dataset manifest and attrition records documenting the prepared inputs. |
| `source/archived_analysis/` | Archived aggregate reports kept as reference values for independent recomputation. |
| `analysis/` | Portable recomputation and audit scripts (CPU only). |
| `build/` | Host-specific scripts used once to assemble the original numerical release. |
| `provenance/` | SHA-256 manifests documenting the original source checkout, the copied experiment files, and the released exports. |
| `data/`, `results/` | Empty placeholders for the numerical exports and recomputed outputs; they are distributed separately. |

Each extension directory carries its own `README.md` and `PLAN.md` with the stage design, and most contain a `release.json` whose digests pin the frozen source and outputs.

---

## Requirements

- **Python 3.12**
- CPU analysis: `python -m pip install -r requirements-reanalysis.txt` (NumPy, pandas, SciPy, PyArrow, scikit-learn, joblib)
- Figure rendering: `python -m pip install -r requirements-figures.txt` (Matplotlib)
- **GPU experiments**: PyTorch + Transformers with local model weights. Stage designs, seeds, norm caps and per-arm settings are recorded in each extension's `PLAN.md` and `release.json`. The historical environment assumed a Linux host with models mounted under `/gemini/data-1`; extension run scripts and READMEs still reference those mount paths, so point them at your own checkout before running.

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

The `analysis/` scripts fall into three groups, depending on what they need besides this repository:

**1. Recomputation from the numerical exports** — requires the prompt-level exports in `data/` (distributed separately) and reads reference values from `source/archived_analysis/`:

```bash
python analysis/recompute.py                      # main numeric tables and success events
python analysis/recompute_mechanism.py            # endpoint sensitivity, trajectories, direction effects
python analysis/recompute_directional.py          # requested-direction rank table
python analysis/recompute_followup_intervals.py   # v4/v5 candidate and answer-predictor intervals
python analysis/recompute_crossed.py              # crossed label/order contrasts (needs the crossed endpoint CSV)
python analysis/verify_checkpoint_exports.py      # endpoint data vs. derived outcomes and parsed answers
python analysis/verify_crossed_records.py         # crossed endpoints vs. complete source records
```

**2. Source integrity — runs as-is, no external inputs:**

```bash
python analysis/verify_frozen_source.py           # released source vs. digests in the frozen releases
```

**3. Displayed-value audits and figure rendering** — these compare computed numbers against the **manuscript LaTeX sources, which are not part of this repository**; they run only when the manuscript sources are placed accordingly:

```bash
python analysis/verify_manuscript.py              # every displayed main-table cell
python analysis/verify_supplement.py              # selected supplementary tables
python analysis/render_figures.py                 # redraws the result figures (needs figure_inputs/ TeX values)
```

`analysis/verify_release_hashes.py` validates files against `provenance/release_sha256.json`, the manifest of the original complete release; because this repository is a code-only subset, it passes only on the original release, not on this tree.

---

## What is not included

- **Prompt-level numerical exports** (`data/endpoint_records/`, `data/derived/`, the crossed-record file) and **recomputed tables** (`results/`) — archived separately by the authors.
- **Manuscript sources** — LaTeX, figures, and Word deliverables.
- **The original-layout development snapshot** (tests, offline/scheduling entry points for the historical compute environment, and the upstream corpus-preparation trees). Its per-file SHA-256 inventory is preserved under `provenance/`.
- **Model weights, tokenizers, and source datasets** (MovieLens-1M, MovieLens-25M, Amazon Beauty, Steam), which remain subject to their own licences. The prepared inputs, their manifests and the frozen dataset attrition records are documented under `source/dataset_manifests/`.
- **Original experiment checkpoints** (the full run outputs behind the exports).

A fresh GPU rerun therefore requires the original datasets and their prepared inputs, the exact model weights and tokenizers, and a machine configuration matching the frozen manifests.

---

## Provenance

`provenance/` records the SHA-256 of every file in the original source checkout (not redistributed here), the original path and digest of each copied experiment file, and the hashes of the released exports. Each exported endpoint record carries the digest of its source checkpoint, so the extraction link can be verified whenever the original archive is available. Those digests document what was run; they cannot by themselves establish that inference happened exactly as recorded without the original files and weights.

---

## License

The source code is released under the MIT License; see [`LICENSE`](LICENSE) in the repository root. The copyright line references this paper's title; confirm redistribution terms for any corpus- or model-derived files before publishing.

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
