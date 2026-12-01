# Independent K20 validation on MovieLens-25M

The frozen release selects 1,376 evaluation users and eight smoke users from the unused train-core population. Selection uses a fixed hash order after excluding the historical processing ledger and every earlier v3 cohort. Each user has one held item and 19 distinct negatives excluded from their full observed interaction history, with three fixed candidate permutations.

The two primary comparisons in each model are the user-level Brier difference between matched-capacity boosted predictors and the user-level joint-success difference between probability-band feedback and the original joint controller. BASE and AUG use identical fixed hyperparameters and are fit on the previous calibration users. AUG adds the log projection-ratio feature. Both predict the original controller’s strict endpoint. Each controller uses the same relative norm cap, trust radius, update limit, stable winner and terminal stopping criteria. Online suffix evaluations, backward calls, wall time and ranking utility are reported by method.

The power calculation uses the paired Brier gain variance on the earlier evaluation users and a target difference of 0.003. It uses 80% normal-approximation power under the four-comparison correction, rounds up from the larger of the two model estimates, and allows 2% for undefined single-group candidates. These choices and model/record hashes are in [release.json](release.json).

Run `bash run.sh` from this directory to execute or resume the two smoke runs, then evaluate both models serially and summarize the results. Completed prompt checkpoints are verified before reuse. The final analysis writes `validation_results.json` and `validation_predictions.parquet`.
