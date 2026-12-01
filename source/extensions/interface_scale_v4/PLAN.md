# Candidate-scale and response-interface extension (v4)

## Question and design

Test whether group-probability-preserving choice control survives two changes to the
closed-set ranking task, separately and jointly. Reuse the four existing datasets,
the two frozen 8B models, and the same per-user three candidate permutations.

| Arm | Candidates | Assistant prefix |
|---|---:|---|
| Reference (frozen v2/v3) | 20 | `The best option is <` |
| Scale | 10 | `The best option is <` |
| Interface | 20 | generation start, empty prefix |
| Joint change | 10 | generation start, empty prefix |

The user-message prompt, user history, model, layer fraction (0.75), relative
activation budget (0.05), probability tolerance (0.01), and controller steps
remain fixed. The 10-item arm is a nested subset of each user's existing 20-item
candidate set: retain the held-out positive and select nine negatives using a
predeclared SHA-256 item hash, independent of logits and outcomes. Apply the same
subset to all three original permutations, retain their relative order, and
relabel options A--J. Head/tail membership and training-only popularity are
sliced from the original metadata. Single-group rows stay in the denominator
as structurally undefined; report their count separately. The 20-item arms use
the original A--T labels and metadata.

For each dataset, select the first 128 users of the already frozen evaluation
order; use all three permutations. Analysis resamples users, not prompts. Both
models and all four datasets are planned in advance. The reference is reconstructed
from original per-context frozen outputs; its controller implementation is bytewise
identical to the v4-reused core. Do not select users or methods by observed effect.

## Outcomes and interpretation

Primary event: initial head/tail winning group changes and absolute change in
candidate-conditional head probability is at most 0.01. Report unconditional
event rate (all selected users, three prompts each), structurally admissible
fraction, group flips, and achieved probability change. Also report within-arm
change in NDCG@10, full-vocabulary label mass, and natural top-token-is-label
rate. A generation-start arm with low label mass remains a conditional-choice
result and cannot establish natural-format recommendation control.

Run the fixed joint controller and three fixed controls: projected one-shot at
0.05, iterated projection, penalty-1, and unconstrained margin feedback. All use
the same fixed budget and update rules from v2/v3. No new calibration or
hyperparameter selection uses evaluation data. Use paired user bootstrap with
10,000 draws and familywise correction for the six planned reference-versus-arm
contrasts (three arms, two models) within each dataset; report all cells and
negative outcomes. Dataset/model/arm interactions are descriptive unless
explicitly tested.

## Gates and reproducibility

1. Static audit: source and input hashes, identical user/positive/history across
arms, nested sets, no target marker in prompts, 10/20 distinct single-token
labels, valid head/pop arrays, split integrity, deterministic selections.
2. Development smoke on each model and arm: baseline repeat and batch replica
equality, native/suffix full-vocabulary and gradient equality, finite logits,
actual BF16 writeback within budget. Fix implementation bugs before freezing.
3. Freeze source, protocol, and input hashes before opening selected evaluation
rows. Run sequentially with atomic per-context commits; rerun the same command
after a restart. Preserve every failure and do not overwrite v2/v3 results.
4. Independently reconstruct event and utility metrics from saved candidate
logits, compare to the runner's values, and audit all checkpoints before analysis.

The full factorial is computationally large. A smoke result is an execution
check, not evidence for the scientific claim. The existing four-dataset paper
remains the current result until all planned v4 cells are complete and audited.
