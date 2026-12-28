# Bayesian used_wrong score — feasibility experiment

## Objective
Implement a small, reproducible experiment to determine whether historical corrective feedback combined with LLM-based contextual plausibility improves semantic error detection and intended-expression inference. Do not implement the entire memory system yet.

## Research motivation
- Qian & Levy (2026): context-sensitive noisy-channel modeling of grammatical errors; motivates combining prior plausibility and empirically informed error likelihoods.
- Clark et al. (2024): computational precedent for Bayesian inference incorporating semantic substitutions; not evidence of superior predictive accuracy.
- Zavaleta et al. (2025): supervised tree-based prediction of word production errors provides an alternative approach.

## First task: inspect the repository
Locate the existing WildFeedback extraction scripts, data, schemas, configuration and tests. Report dataset size, eligible observations, repeated expression pairs, context coverage, whether stable user identifiers exist, and whether verified correct usages are available. Reuse existing conventions. Do not assume all uncorrected expressions are correct. Do not overwrite source data. Flag blockers before making consequential design choices.

Existing observation schema (illustrative; verify actual files):
```json
{
  "observation_id": "...",
  "from_expression": "accuracy",
  "to_expression": "precision",
  "context": "classification evaluation",
  "evidence": "...",
  "evidence_type": "...",
  "eligible_for_used_wrong_score": true
}
```
Here `from_expression` is observed, `to_expression` is intended. Confirm this direction in existing code. Only verified eligible semantic substitutions should contribute to the initial experiment. Exclude behavior mismatches and preference-only edits unless explicitly justified.

## Mathematical framework
Let O be the observed expression, M a candidate intended expression, C the surrounding context with the target span masked, and D historical evidence.

P(M | O,C,D) ∝ P(O | M,C,D) P(M | C)

Normalize across candidates, including the unchanged expression M=O. The dynamic error probability is the sum of posterior probabilities for M != O (conditional on the candidate set). Historical feedback updates the error-channel parameters, not a permanently stored P(E|O).

Distinguish these quantities:
- Historical channel likelihood: P(O | M,C,D).
- Dynamic replacement posterior: P(M | O,C,D).
- Dynamic error posterior: P(M != O | O,C,D).
- Observed correction share: P(M | O, recorded correction,C). This is not an absolute error rate or a channel likelihood.

The exact intended meaning of the existing `used_wrong` field must be checked before changing it. Recommend storing channel evidence separately from dynamic scores.

## LLM prior estimation
For the first experiment, use known target spans and candidate replacements from historical memory, plus the unchanged expression. Do not score every word. Candidate retrieval and span detection can be evaluated separately later.

Provide the LLM with masked sentence, preceding conversational context, and candidate expressions in randomized order. Ask for relative contextual plausibility, without revealing which expression was observed, which was corrected, or the feedback label. Require structured JSON with one nonnegative score per candidate. Normalize scores; validate output, handle failures, and cache results using context, candidates, model and prompt version. Treat normalized LLM judgments as heuristic priors, not validated probabilities. Use existing model/API configuration, never hardcode secrets, and estimate cost before large runs.

## Historical evidence and storage
Start with JSONL observations and a derived JSON count table (or existing database if appropriate). Preserve immutable observations and deduplicate by observation ID. Suggested fields:
- observation_id, conversation_id, user_id (nullable, only if available), observed_expression, intended_expression, context, evidence, is_error, verification_status, source, is_synthetic
- optional target span, observed sentence, intended sentence, context key

Derived channel table: intended_expression, context_key, user_id (optional), counts by observed expression (including unchanged), prior parameters, model version. Store raw counts separately from smoothing parameters. Initially pool contexts/users if evidence is sparse; document pooling. Do not invent user IDs. Keep an OTHER outcome if using a fixed candidate vocabulary.

With verified intended-expression exposures, use a Dirichlet-Categorical model: predictive P(O=j | M,C,D) = (n_j + alpha_j) / sum_k(n_k + alpha_k). Use configurable smoothing, favor a plausible no-error prior, and test sensitivity to prior choices. Increment counts only for new verified observations. Correct usages have O=M.

CRITICAL: correction-only WildFeedback records cannot identify absolute channel probabilities, because correct usages and total intended-expression exposures are missing. If this is the case, report correction shares descriptively and use a separately labeled controlled dataset with known exposures to test the full Bayesian mechanism. Do not silently treat correction counts as channel probabilities. Synthetic rates are experimental assumptions, not natural user error rates.

## Evaluation dataset
Use eligible WildFeedback examples where possible. Construct verified correct examples and controlled semantic substitutions (including cases where the same observed expression is appropriate in one context but wrong in another). Preserve source provenance and synthetic status. Manually review a small pilot set. Split by conversation before generating variants to prevent leakage; do not use held-out feedback in prior prompts or count updates. Report natural and synthetic results separately. Start with a small number of recurring correction pairs, based on the data audit rather than an arbitrary quota.

## Model comparison
Implement on identical held-out examples and candidate sets:
1. Prior-only: normalized LLM plausibility.
2. Likelihood-only: normalized historical channel likelihood across candidates (uniform intent prior).
3. Full noisy-channel: normalized product of prior and likelihood.
4. Optional: unsmoothed frequency channel vs Bayesian-smoothed channel, where estimable.

Evaluate error detection (precision, recall, F1, Brier score), intended replacement accuracy, candidate coverage and performance with increasing historical evidence. Select thresholds on validation data, not test data. Report sample sizes, failures, and limitations. Do not claim population calibration from artificially balanced test sets.

## Deliverables
- Dataset audit and proposed implementation plan before major changes.
- Small Python prototype with separate prior scorer, historical channel estimator, posterior inference, and evaluation modules (adapt to repo conventions).
- Reproducible CLI/config, cached LLM calls, unit tests for normalization, directionality, deduplication, zero counts and no-error cases.
- Results table and README explaining how to run the experiment and interpret scores.

Begin with repository inspection and a short plan. Ask for clarification if the existing score definition, data availability, or API budget blocks a valid implementation.
