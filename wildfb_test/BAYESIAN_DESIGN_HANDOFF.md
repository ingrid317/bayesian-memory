# Per-word error scoring | Current pilot design

## Agreed scope

The immediate goal is a software check. Given a sentence, return one result per word in its original order and flag words whose estimated error probability reaches a threshold. Use synthetic data only. Ignore sentence meaning and prior conversation. Stop at the flag. Do not retrieve, generate, rank or substitute alternatives. No LLM calls, natural-data ingestion, personalization claims or performance study are needed. The implementation remains pending design review.

## Proposed scoring rule for this pilot

Define an error as a synthetic occurrence labeled by the scenario author as unintended. Record every occurrence in a separate history, including confirmed appropriate uses. Given observed word O and synthetic history D, estimate P(error | O,D) directly. The practical question is how often this written word was unintended among all its recorded uses. The earlier noisy-channel design asks a different question and requires candidate intentions. This simpler model changes the statistical target for the pilot.

- Keep synthetic history in JSONL with a unique occurrence ID, sentence ID, source text, target offsets, observed word, boolean is_error and synthetic provenance. Include repeated words as distinct occurrences. Reject conflicting labels for one ID and skip identical repeats. Missing labels are unknown. Keep test sentences separate from history.
- Group by normalized observed word. With e errors and c confirmed appropriate uses, use a Beta(a,b) prior and the posterior predictive score (e + a) / (e + c + a + b). Store counts separately from settings. This denominator includes all observed uses of that word. Existing correction-only fixtures and used_wrong_score cannot supply it. Leave memory.py unchanged.
- Proposed smoke-test settings only: a = 1, b = 9, threshold = 0.30. Flag when score >= threshold using unrounded values. An unseen word receives 0.10 and an explicit no-history status. These arbitrary settings make boundary checks easy. They do not estimate real error prevalence.
- Proposed English tokenization: use runs of letters with internal straight or curly apostrophes, split at hyphens, skip punctuation and standalone numbers, and case-fold for lookup. Return original spelling, zero-based start and exclusive end character offsets, counts, score, history status and flag for every occurrence. Preserve repeated tokens and include common function words.
- Context-free scoring gives the same normalized word the same score everywhere while history is fixed. It cannot tell which particular occurrence is wrong. A flag means review later. Scoring an input never changes the history.

## Implementation order after review

1. Create an isolated pilot folder with settings, a labeled synthetic history, independent input sentences and expected outputs. No dependency on WildFeedback or provider credentials.
2. Validate occurrences, deduplicate and derive counts. Verify that replay leaves them unchanged and that invalid labels fail visibly.
3. Tokenize each input, look up counts, calculate scores and apply the threshold. Expose a small command-line interface with deterministic JSON output.
4. Check hand-calculated results, repeated words, case, contractions, punctuation, empty input, unseen words and threshold equality. Verify adding a confirmed error raises the score and adding a confirmed correct use lowers it. Reruns must produce identical results.

**Hypothetical acceptance example.** For “Discuss, then discuss.” assume five errors and five appropriate uses of discuss, with no history for then. Expect three results in order. Both instances of discuss score 6/20 = 0.30 and are flagged. Then scores 1/10 = 0.10 with no history and remains unflagged. No alternatives appear.

---

# Background only | Earlier proposal and repository audit

The following material preserves the original audit and possible future research directions. The current pilot above supersedes the earlier implementation plan, including its known-span restriction, candidate retrieval, contextual scoring and evaluation requirements.

This is a standalone brief for a future experiment in a separate folder. No implementation, data collection, model calls, or scoring changes are approved by this draft. The source project is wildfb_test. Read BAYESIAN_FEASIBILITY.md for the research proposal and RESEARCH_NOTES.md for the existing count semantics.

## Research question

At a known target span, does adding historical evidence to contextual plausibility improve both detection of an unintended expression and recovery of the intended expression? Measure how often the system would incorrectly change appropriate wording. Keep span detection and generalization to unseen words outside the first pilot.

## Local evidence at inspection

| Source | Findings | Implication |
| --- | --- | --- |
| AGENTS.md and inspect_data.py | The project reports 1,017,754 utterances in microsoft/WildFeedback, sat_dsat_annotation, train. The script pages through the Hugging Face viewer by offset. | This is a previously reported split size. Only the saved sample was checked here. |
| reconstr_convo.py and conversation_analysis/reconstructed_conversations.json | Rows 0–65 contain 33 User and 33 Agent messages. Five candidate conversations begin at 0, 10, 24, 30 and 46. All have content, sequential UtterranceId values, alternating roles and expected TurnId pairs. | Resets at zero remain a boundary hypothesis. No stable user ID or native conversation ID is present. Only 28 user turns have preceding within-conversation history. |
| conversation_analysis/phrase_pair_observations.json and mismatch_analysis.json | Both contain the same three observation IDs and pair records. All three have context and evidence. Quotes match user rows 4, 52 and 14 respectively in file order. They describe a behavior mismatch, assistant referent mismatch and task clarification. | Zero eligible corrections, zero recurring eligible pairs and zero verified unchanged usages. Keep these as extraction negative controls. They do not establish correct intent at any target span. |
| filtering.py and filtering_config.json | Conversation-level EXPLICIT, IMPLICIT or NONE with nested word_pairs. Checks include ordered user turns, expression presence and verbatim quotes. OpenRouter model google/gemma-4-31b-it:free, sample size two. Four HTTP 429 failures across conversations 1 and 2 in lexical_annotation_failures.jsonl. No lexical_annotations.jsonl found. | Failed requests are missing observations. No successful annotation-to-memory conversion was found. The three controls cannot be attributed to successful runs from these logs. |
| tests/fixtures/synthetic_phrase_pair_observations.json | Four eligible rows, three unique IDs. discuss → negotiate occurs twice across supplier pricing and salary adjustment. discuss → debate occurs once in a classroom context. All three have short context labels and feedback, none has an original sentence or span. | Useful for count tests only. The fixture provides neither exposure totals nor a held-out evaluation set. |
| memory.py and tests/test_memory.py | Under controlled test_user, each exact case-sensitive from_expression points to to_expression edges with full observations. First eligible ID wins across the graph. Edge used_wrong_score counts distinct eligible IDs. Retrieval sums outgoing counts and ranks edges. Tests cover controls, ranking, provenance, direction and replay. | No saved memory snapshot found. The updater trusts eligibility. Preserve its behavior and never assign WildFeedback to test_user. |

These findings describe the available files. The five conversations have no documented exhaustive adjudication. The prevalence of lexical imprecision in the larger dataset remains unknown.

## Why the denominator changes the experiment

Let O denote observed wording, M intended wording, C masked context and D earlier evidence. Existing memory looks up O → M. Its counts can describe the share of recorded corrections pointing to each M for a given O. For example, two of three distinct synthetic corrections of discuss point to negotiate. That fraction says nothing about how often someone intending negotiate writes discuss. Even a correction share is undefined for the current natural sample.

To estimate the latter probability, group **all sampled uses intended as negotiate** together, including correct uses of negotiate and other observed outcomes. People may correct only certain errors. Adding a convenience sample of correct uses to volunteered corrections still leaves unknown selection bias. Smoothing cannot recover the missing sampling process.

## Proposed data collection

1. **Natural evidence.** Sample bounded conversation batches with recorded revision or snapshot hash, row ranges and selection rule. Screen user turns regardless of satisfaction. If filtering, review some screen negatives to assess missed cases. Record denominators at each stage. Require an earlier user span, later explicit self-correction of that span, and manually confirmed semantic substitution. Exclude assistant errors, preference changes, task changes and ambiguous intent. Keep uncertain cases separate. Have a second reviewer check a subset and record disagreements. Report recurring pairs and correction shares only where supported.
2. **Controlled evidence.** Start with the fixture vocabulary as a proposed engineering pilot only. Write independent scenarios with specified intents for discuss, negotiate and debate. Include correct uses for every intent and contrasts where discuss is appropriate or inappropriate. Have reviewers check contextual fit and ambiguous alternatives before scoring. Specify the exposure schedule and substitution rates in advance, including how often each intent stays unchanged. Record every trial, even when there is no feedback. Vary the assumed rates and avoid deriving the test labels from the fitted estimator. For a human study, collect the participant's intended expression independently on sampled trials including unchanged uses. Track assigned goals separately from confirmed intent.
3. **Personalization.** A pooled experiment tests whether history helps under the chosen conditions. To test personalization later, obtain consented stable participant identifiers and repeated histories. Compare matched history with pooled and shuffled histories on the same cases. Synthetic profiles can test this logic under explicit assumptions only.

## Proposed interface for a separate folder

Keep source paths configurable and read-only. Store new artifacts under the experiment folder. Use a manifest with input hashes, split groups, seeds, sampling parameters, model and prompt versions, and run settings. Keep raw text and caches private. Review redaction before transmitting context.

- **Import and review.** Flatten each candidate in word_pairs. Map original_expression or from_expression to O and intended_expression or to_expression to M. Preserve original IDs as aliases. Resolve conversation and utterance references to dataset rows. Use source snapshot, original row and exact character span to identify one occurrence across repeated feedback and reruns. Quarantine conflicting labels. Keep request IDs separate from event IDs.
- **Observation JSONL.** Retain observation_id, source, is_synthetic, nullable user_id, conversation or scenario group, trial order, original and feedback rows, original text, start-inclusive/end-exclusive character offsets in the saved text, O, M, evidence, evidence_type, verification_status, label source, sampling design and split. Verify the slice equals O. Derive is_error from adjudicated O and M. Track correction eligibility and channel inclusion independently. A verified unchanged trial contributes only to the channel. A selected natural correction may qualify only for correction memory.
- **History and candidates.** Build exact outgoing alternatives from training corrections only, always including O. Freeze the candidate set per case across methods. Never add a missing gold answer. Report uncovered cases and unchanged-only cases separately. For an isolated scoring experiment, predeclare a fixed controlled vocabulary and label that condition separately from retrieval.
- **Channel estimator.** Rebuild a derived JSON table from unique verified exposure trials, grouped by M and counting O. Initially pool contexts within each experimental population, approximating P(O | M,C,D) by P(O | M,D). Keep natural and controlled evidence separate. Fix the observed vocabulary including OTHER across intent rows. Store counts separately from positive Dirichlet parameters. Predict each outcome with (count + alpha) divided by the sum of all counts and alphas in that intent row. Compare several prespecified diagonal strengths favoring unchanged usage. Flag rows relying entirely on smoothing.
- **Context scorer.** Supply only earlier conversation text, the sentence with the known span masked, and randomly ordered candidates. Exclude later replies, summaries, feedback, analyst context labels, frequencies and the observed candidate's identity. Reuse the provider configuration pattern with a separate prompt and environment key. Validate exact candidate coverage, finite nonnegative scores and positive total. Normalize once and share cached judgments across methods. Key by full masked input, ordered candidates, model, prompt and settings. Log failures and limit retries. Estimate requests and cost before any live run.
- **Inference.** Normalize contextual scores alone, channel likelihoods alone under uniform intent, and their elementwise product over the same candidates. The combined error score is one minus the normalized weight of O. Record the top intent and the best alternative separately. Treat these as candidate-dependent estimates with heuristic priors. Store per-case predictions separately from memory. Never update counts from predictions.

## Evaluation and sequence

1. Agree on the claim, labeling standard, vocabulary and exposure schedule. Split by source conversation or scenario family before making variants. Reserve validation and test groups. Within longitudinal histories use only earlier trials. Keep test feedback out of prompts, retrieval and counts.
2. After approval, implement the importer and audit first. Manually inspect a small pilot. Test duplicate and conflicting IDs, exact spans, channel direction, unchanged trials, unseen intents, normalization, invalid scores and split isolation offline.
3. Implement channel, prior, inference and evaluation as separate small modules with a shared CLI/config. Check hand-calculated cases before model calls. Include a smoothing-only baseline with zero history to separate the benefit of a strong unchanged assumption from learning. Hold candidates fixed when varying history size to isolate scoring effects.
4. Select thresholds on validation only. Report held-out precision, recall, F1, false positives on unchanged trials, Brier score, top intent accuracy and replacement accuracy on true errors. Report gold candidate coverage, end-to-end accuracy counting missing gold as a miss, accuracy conditional on coverage, failures and sample sizes. Compare methods on identical scorable cases. Report natural and controlled results separately. Balanced trials cannot establish population calibration.

**Decision for discussion.** The recommended first claim is limited to controlled feasibility. Natural evidence collection can proceed independently after review. A claim about real personalized error probabilities would require repeated linked observations with independently verified intent and a defensible exposure sampling design.
