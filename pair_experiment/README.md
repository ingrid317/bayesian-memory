# Multi-turn expression pairs

Run from hci_proj. The original category baseline is untouched.

```powershell
.\.venv\Scripts\python.exe pair_experiment/run.py
.\.venv\Scripts\python.exe pair_experiment/test_pairs.py
```

These offline commands use provisional pilot_labels.json for conversations 8 and 52.
They were selected for revisions, so the counts do not estimate population rates.
Candidate indices are zero-based. Null means unknown. The pilot treats the user's
preferred wording at turn 6 of conversation 52 as evidence about subsequent
requests to remove the AI-art instruction. Review that assumption before analysis.
Repeated replies are correlated. The agent can meet one constraint and miss another.

## Astra workflow

The following commands send data to OpenAI and use the existing shared Astra
budget ledger. Start small. Extraction sends the conversation text. Prior
estimation sends each masked user input with earlier turns and candidate labels.

```powershell
.\.venv\Scripts\python.exe pair_experiment/run.py --extract 2
.\.venv\Scripts\python.exe pair_experiment/run.py --astra --priors
```

--extract N enables extraction for the first N source conversations. Already
cached matching conversations are included even beyond N. Increase to 60 for
the current full dataset. --astra alone rebuilds from the local Astra cache.
--priors alone scores the offline pilot using live priors. The script reads
OPENAI_API_KEY from the environment or root .env. Outputs live in pilot/ or
astra/ respectively. Failed validation leaves raw responses in astra/raw/.
Review the JSON string in raw before retrying. Do not share raw conversations
or prior inputs as public research artifacts without reviewing their contents.

## Interpretation

- observations.jsonl holds the evidence, labels, source IDs and revision links.
  The candidate order in this file is sorted after resolving the original indices.
  Compare canonical candidate choices, not literal substrings of agent prose.
  Unknown choices do not contribute to likelihood counts.
- pair_registry.json uses a stable hash of the unordered, NFC-normalized,
  whitespace-collapsed pair. Case and wording matter. Review paraphrases
  across conversations for consistent labeling. Category and register are metadata.
- historical_likelihoods.jsonl contains both directions with Beta(1,4) updating.
  These full-data summaries are descriptive. Scoring recomputes the counts.
- prior_inputs.jsonl excludes current agent replies, annotation labels and later
  turns. Candidate selection still uses retrospective evidence and needs review.
- cross_conversation.json excludes the complete target conversation.
  earlier_turns.json only includes same-conversation evidence available strictly
  before the target user message. Both use separate rates per intended candidate.
  Zero history gives 0.20. Scores require a cached prior and known observed choice.
  Empty score files mean no available predictions. The score estimates disagreement
  with the agent interpretation, not user error.

## Second pass for registered pairs

Run from hci_proj with the root virtual environment.

```powershell
.\.venv\Scripts\python.exe pair_experiment/usage.py
.\.venv\Scripts\python.exe pair_experiment/plot_pairs.py --usage
```

The default scan uses the Astra summary's conversation IDs and registered pairs.
Add --dataset pilot to either command for the separate offline pilot.
Outputs live in each dataset's usage folder. literal_hits.jsonl finds the
same case-sensitive candidate phrase with word boundaries in a user message
and the next reply. A mention can be ambiguous or negated. Hits do not
automatically become observations. Inspect overlapping_pair_ids for duplicate
evidence. correct_usage.jsonl includes all matching canonical choices.
exact_shared_wording checks the intended phrase in both full messages.
exact_user_span checks equality to the extracted user span.

Optional paid semantic search uses the existing Astra ledger and sends the
registry and source text to OpenAI. Run usage.py --propose to create
usage/proposals.json. Review turn evidence, candidate indices, registration
overlap and revision status. Append accepted entries to reviewed_usage.json
beside the original observations file, including errors and uncertain uses.
Run usage.py again. The supplied C002 turn 8 addition is provisional.
No proposals enter counts automatically. Use the combined observations file
for both correct and incorrect counts. A correct-only sample cannot estimate
error rates. The original priors and posterior files remain unchanged.
