# Interface and candidate-scale extension v4

The [plan](PLAN.md) fixes a paired 2×2 design on the existing four datasets and
two local 8B models. The K20/prefill reference comes from frozen v2/v3 results;
the three new arms change K20→K10, assistant prefill→generation start, and both.
No source data, model weights, or prior experiment outputs are modified.
The pre-run checks and historical GPU bootstrap incident are documented in
[PREFLIGHT.md](PREFLIGHT.md).

The foreground, resumable queue was run to completion with:

```bash
python -u /gemini/code/research/rec_bias/LatentSteer/research_geometry_decision_v1/extensions/interface_scale_v4/pipeline.py
```

The queue verifies inputs, runs all development smoke contexts, independently
audits them, freezes the evaluation release, runs every held-out context,
independently audits the result, and produces paired user-bootstrap tables.
Restarting the same command restores atomic per-context checkpoints. Progress
appears in `pipeline_state.json` and `pipeline.log`; each job has a
`outputs/{split}/{dataset}/{model}/run_record.json` and verified `parts/` commits.
`supervisor.py` retries only platform GPU-bootstrap exit 151 every five minutes
and stops on scientific or code failures; its state is in `supervisor_state.json`.

Completed status: `pipeline_state.json`, `supervisor_state.json` and
`outputs/analysis/analysis_manifest.json` all report `complete`.
Static input and nested-set checks are in [audit_inputs.json](audit_inputs.json);
sampling diagnostics are in
[candidate_sampling_bias_report.json](candidate_sampling_bias_report.json).
Independent outcome audit in [audit_evaluation.json](audit_evaluation.json)
passed 9,216 new contexts and 44,370 defined five-method outcomes. The
four-arm, eight-cell results and 24 paired contrasts are in
`outputs/analysis/summary.csv` and `outputs/analysis/paired_joint_contrasts.csv`.
The updated paper is in `../../manuscript/anti_defensive_v4/`.
