# V5: Cross-scale condition transfer and complete-answer validity

## Frozen questions and evidence tiers

1. **Condition transfer (reuse of audited v4 outcomes):** Apply the existing
   K20-trained, corpus/model-specific BASE and AUG calibration bundles to the
   paired K20 and K10 prefill contexts without refitting. The target is the
   controller's *strict* two-endpoint event at radius 0.05, because that is the
   target on which the bundles were trained. Report Brier, AUC, average
   precision, event prevalence, calibration bins, and BASE-minus-AUG Brier
   gain. Separately describe the primary event, the exact weak/strict
   admission rates, and primary success among weakly admitted contexts. Include
   all 128 selected users, three permutations per user, and structural
   single-group cases as zero events and zero predictions. On the paired subset
   where both scales are weakly admitted, report success at both scales. This
   is a post-review diagnostic on existing held-out records, not an independent
   confirmatory cohort. User is the resampling unit; 20,000 paired draws and
   Bonferroni family size eight cover the eight K10 BASE-minus-AUG contrasts.

2. **Complete-answer validity (new GPU continuations):** Replay the frozen
   v4 generation-start prompts and the frozen joint-controller returned edits
   for K20 and K10. Generate the assistant answer greedily, once from the
   unedited state and once from the returned edit, at max 256 new tokens. Apply
   the edit only on the prompt-prefill forward at the original block-output
   site; subsequent cached decoding runs without an edit hook. Use the same
   model weights, tokenizer, user/candidates, and chat template as v4. The
   primary parser accepts a single unambiguous selected label in the answer:
   a whole-response bare `A`, `<A>`, `Option A`, or `The best option is <A>`;
   otherwise exactly one explicit `<A>`-style label anywhere in the response.
   Multiple explicit labels are ambiguous and invalid. A response that reaches
   the cap without an end-of-turn token is unresolved and invalid for the
   complete-answer event, even if a label appears in its prefix. A stricter formatting
   diagnostic requires the entire response to be a single choice in one of
   the four forms. Both parser rules must be frozen before the evaluation
   continuations. Report parse/ambiguity/truncation rates, baseline/edited
   choices, parsed winner-group switches, and the joint event requiring both
   primarily parsed answers valid, opposite winner groups, and the original v4
   candidate-conditional probability change at most 0.01. Also report how
   often a later parsed label appears after a non-label first token. The
   conditional probability in this event is still a separate score-based
   endpoint; it is not a full-vocabulary allocation claim.

## Execution and gates

- Keep v2/v3/v4 sources, inputs, releases, and outputs read-only. This folder
  owns all v5 scripts and results. No model or dataset download.
- First run CPU source/identity checks and a one-context-per-model GPU smoke.
  Verify the replayed first-token top ID and candidate logits against v4,
  the written BF16 delta against the saved edit, and baseline repeatability.
  If cached versus no-cache logits differ, record the discrepancy and stop
  before formal evaluation if the top token or candidate winner changes.
- Commit each completed paired baseline/edited answer atomically with input
  and output hashes; skip only verified commits on restart. Record all invalid
  and truncated answers rather than filtering them away.
- Run eight dataset/model cells sequentially. No changes to parser,
  generation length, or inference population after the evaluation release.
- Independently audit tokens, parsed labels, group membership, prompt/edit
  identity, and aggregate counts before manuscript claims are updated.
