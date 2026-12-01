# V5: condition transfer and complete-answer validity

The [plan](PLAN.md) defines two supplementary studies without changing the
v2/v3/v4 releases or downloading models.

## Condition transfer

`predict_transfer.py` applies the frozen K20-trained BASE and AUG predictors
to 3,072 paired K20/K10 prompts (6,144 arm-contexts) without refitting. The
completed outputs are under `outputs/prediction_transfer/`. The independent
[code and interpretation audit](PREDICTION_AUDIT.md) verifies exact row-wise
parity with the frozen K20 held-out predictions and a separate 50,000-draw
user bootstrap. None of the eight K10 BASE-minus-AUG Brier intervals excludes
zero after the eight-comparison correction; six point estimates favor AUG.

## Complete-answer continuation

`answer_parser.py` and `generate_answers.py` replay the audited v4 no-prefix
prompts and joint-controller edits, then greedily decode to EOS or at most 256
new tokens. An edited response is valid only if baseline and edited answers
both finish and each contains one unambiguous candidate choice. Strict
single-label compliance is reported separately. The eight GPU smoke cells
passed exact first-step candidate-logit and BF16-writeback parity. The
development records for shorter 48- and 128-token caps remain under
`outputs/smoke_dev48/` and `outputs/smoke_dev128/`.

The evaluation release is `generation_release.json`. Run or resume the
sequential queue with:

```bash
python -u /gemini/code/research/rec_bias/LatentSteer/research_geometry_decision_v1/extensions/conditions_generation_v5/pipeline.py
```

Each context commits atomically; the queue skips verified commits after
restart and runs `analyze_answers.py` only after all eight cells succeed.
Current state is in `pipeline_state.json`; cell-level state is in
`outputs/evaluation/{dataset}/{model}/run_record.json`.

`boot_guardian.py --once` safely restarts the queue from verified commits when a retained-container restart ends the process. The platform reset `/usr/local/gemini/runtime.d/user.sh` to `sleep infinity` on the 2026-11-06 reboot, so this hook is not a verified persistent auto-start mechanism. The experiment is now complete; `pipeline_state.json` and `outputs/analysis/manifest.json` both report completion. The analysis audited 6,144 contexts, including 186 single-group prompts. The manuscript and source-verified result tables are under `../../manuscript/anti_defensive_v5/`.
