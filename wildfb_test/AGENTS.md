# Project Context: Personalized Memory for Lexical and Semantic Imprecision

## 1. Research Background

This is an HCI research project investigating how AI agents can use personalized memory to better understand a user's intended meaning when their linguistic expressions are imprecise.

The underlying problem is that users sometimes select words that are semantically related to their intended meaning but do not accurately communicate their intentions. These words are not necessarily grammatically incorrect, but their semantic or pragmatic implications may differ from what the user actually intends.

Examples include:

- Discussion vs. negotiation
- Prediction vs. forecast
- Test vs. experiment

For example, a user might ask an AI agent to help them discuss a price with a supplier when their actual goal is to negotiate a lower price. Although discussion and negotiation are semantically related, interpreting them differently could lead the agent to take different actions.

The goal is not traditional grammar correction. It is personalized lexical-intent alignment.

## 2. Research Objective

Investigate whether an AI agent can learn an individual user's recurring patterns of lexical and semantic imprecision from historical interactions and use that information to improve its interpretation of future inputs.

The system should eventually be able to:

- Detect potential mismatches between a user's expression and intended meaning.
- Learn from explicit and implicit user feedback.
- Store observations of lexical imprecision in personalized memory.
- Identify recurring patterns of imprecision.
- Retrieve relevant observations when the user uses a previously confused expression.
- Generalize learned patterns to previously unseen but related expressions.
- Improve intent interpretation without incorrectly overriding valid word choices.

An important principle is that semantic similarity does not imply contextual interchangeability.

## 3. Scope of Lexical Imprecision

The broader project is interested in three related phenomena:

### Lexical imprecision

The user selects a word that does not precisely represent their intended meaning.

### Semantic imprecision

The user's expression is semantically related to their intended concept but may be too broad, narrow, or otherwise insufficiently precise.

### Pragmatic misalignment

The user's expression may be linguistically valid but implies a different goal, expectation, or action from what the user actually intends.

The current focus is primarily near-synonym confusion and context-dependent word choice, rather than spelling errors, homophones, or grammatical error correction.

## 4. Proposed Long-Term Memory Architecture

The proposed architecture is partly inspired by HIM-Agent's approach to streaming aggregation and record prototypes.

Reference paper:

PersonalAlign: Hierarchical Implicit Intent Alignment for Personalized GUI Agent with Long-Term User-Centric Records.

The proposed architecture adapts ideas from historical interaction records and aggregation to linguistic imprecision. The lexical graph and scoring mechanisms described below are our own proposed extensions, not mechanisms directly taken from PersonalAlign.

### 4.1 Observation records

Each confirmed instance of lexical imprecision should produce an observation record.

Potential fields include:

- User identifier
- Original expression
- Intended expression
- Original user input
- Linguistic context
- Conversation context
- Intended goal
- User feedback
- Timestamp or interaction order
- Source conversation identifier
- Evidence supporting the interpretation
- Confirmation status

For example:

Original expression: discuss

Intended expression: negotiate

Original input: Help me discuss the price with the supplier.

Feedback: No, I meant negotiate the price.

Context: Supplier pricing

Intended goal: Obtain a lower price

This is a hypothetical example, not an actual WildFeedback record.

### 4.2 Streaming aggregation

As new observations are collected, similar observations could be grouped into recurring patterns or prototypes.

Aggregation may consider:

- Original expressions
- Intended expressions
- Semantic relationships
- Linguistic contexts
- Syntactic roles
- User goals
- Frequency of observed refinements

The exact aggregation algorithm has not been finalized.

### 4.3 Weighted directed lexical graph

The proposed memory representation is a weighted directed graph.

- Nodes represent words, phrases, or lexical concepts.
- Directed edges represent observed relationships between an original expression and its intended alternative.
- Edge weights represent accumulated evidence of a user's lexical imprecision.
- Edge metadata stores contexts, observations, and supporting evidence.

Example:

discuss → negotiate

used_wrong_score = 3

Observed contexts:

- Supplier pricing
- Salary adjustment
- Contract terms

Relationships should be directional. Evidence that a user intended negotiate when saying discuss does not necessarily imply the reverse relationship.

The architecture may eventually incorporate a pre-existing lexical knowledge graph or word bank containing general linguistic relationships. General linguistic knowledge should remain distinguishable from user-specific observations.

### 4.4 Semantic generalization

A long-term research objective is to generalize beyond explicitly observed word pairs.

Potential approaches include:

- Semantic embeddings
- Vector similarity search
- Linguistic relationship categories
- Graph traversal
- Prototype similarity
- Hybrid vector retrieval and graph-based reranking

These are proposed directions, not finalized implementation decisions.

## 5. Current Experiment: Explicit Feedback and Memory Updates

The current experiment intentionally focuses on the simplest component of the proposed architecture.

Do not implement the full graph, prototype aggregation, or semantic generalization yet.

The immediate objective is to test the following mechanism:

1. A user provides an input containing an imprecise expression.
2. The AI responds.
3. The user provides feedback clarifying that their original word choice did not reflect their intended meaning.
4. The system detects the lexical-intent mismatch.
5. The system extracts the original expression and intended alternative.
6. The system increments the corresponding used_wrong_score.
7. When the user uses the original expression again, the system retrieves the historical observation.
8. The AI considers the possibility of lexical imprecision when interpreting the new input.

For the initial experiment, used_wrong_score is simply the number of distinct, validated observations of a directional lexical pair.

Example:

First observation:

discuss → negotiate

used_wrong_score = 1

Second independent observation:

discuss → negotiate

used_wrong_score = 2

The score is not a probability and does not directly modify the LLM's internal attention mechanism.

Instead, it can be used to prioritize memory retrieval and determine what historical information is inserted into the LLM's prompt.

Do not automatically replace every occurrence of a previously confused word. The original word may be entirely appropriate in a different context.

## 6. Dataset: WildFeedback

My research mentor recommended testing the idea using WildFeedback.

Paper:

https://arxiv.org/html/2408.15549v3

Hugging Face dataset:

https://huggingface.co/datasets/microsoft/WildFeedback

Original WildChat dataset:

https://huggingface.co/datasets/allenai/WildChat-1M

WildFeedback contains naturally occurring user interactions and feedback derived from WildChat.

For the current experiment, we are using the sat_dsat_annotation configuration, rather than the generated preference pairs, because we want to inspect original user messages and subsequent feedback.

Dataset loading:

```python
from datasets import load_dataset

dataset = load_dataset(
    "microsoft/WildFeedback",
    "sat_dsat_annotation",
    split="train",
    streaming=True
)
```

Streaming is currently preferred because we are exploring the dataset and do not need to download the entire dataset at once.

## 7. Verified Dataset Structure

The dataset inspection script reported 1,017,754 rows.

The actual schema is:

```text
TurnId: int64
UtterranceId: int64
Role: string
Content: string
Summary: string
Domain: string
Intent: string
Preceeding: string
Satisfaction: bool
Satisfaction-Justificiation: string
Disatisfaction: bool
Dissatisfaction-Justificiation: string
State: string
```

Preserve the exact spelling of these column names, including the apparent spelling mistakes.

### Findings from initial exploration

I have inspected the first 200 sequential rows in two batches of 100.

Each row represents an individual utterance rather than an entire conversation.

Example:

```text
Dataset row 0: TurnId 1, UtterranceId 0, User
Dataset row 1: TurnId 1, UtterranceId 1, Agent
Dataset row 2: TurnId 2, UtterranceId 2, User
Dataset row 3: TurnId 2, UtterranceId 3, Agent
Dataset row 4: TurnId 3, UtterranceId 4, User
```

Observed candidate conversation starts:

```text
[0, 10, 24, 30, 46, 66, 78, 84, 92,
 102, 110, 134, 148, 158, 168, 178, 196]
```

UtterranceId appears to reset to 0 at the beginning of a new conversation.

This is currently a hypothesis supported by initial observations, not a fully validated reconstruction rule.

The dataset contains annotations such as:

- FEEDBACK
- REFINEMENT
- Revision
- Negative_Feedback
- Insufficient_Detail

Examples of actual observed user feedback:

- "it still re renders the animation"
- "still just keeps rerendering"
- "Now it doesnt render at all"
- "those all seem very boring"

These examples demonstrate that dissatisfaction does not necessarily indicate lexical imprecision.

No explicit lexical-imprecision examples have been confirmed yet.

## 8. Known Dataset Limitations

### No explicit user identifier

The inspected schema does not contain a UserId or ConversationId.

It may be possible to reconstruct individual conversations using utterance-index resets and dataset ordering.

However, reconstructing conversations does not establish that separate conversations belong to the same user.

Do not treat a reconstructed conversation identifier as a persistent user identifier.

This may limit our ability to evaluate long-term personalization using WildFeedback alone.

Potential alternatives include:

- Testing memory updates within individual conversations.
- Investigating whether the original WildChat dataset provides usable linkage.
- Using WildFeedback to evaluate feedback extraction.
- Using controlled or synthetic user histories to separately evaluate personalized memory retrieval.

### Lexical imprecision is not explicitly annotated

WildFeedback provides satisfaction and dissatisfaction annotations, but it does not explicitly identify original and intended lexical expressions.

We need to develop an additional extraction mechanism.

### Dissatisfaction is not sufficient evidence

A dissatisfied user may be responding to:

- An incorrect assistant response
- A factual error
- Poor response quality
- Missing details
- Incorrect formatting
- A misunderstanding unrelated to word choice

These cases should not automatically increment used_wrong_score.

### Explicit versus inferred evidence

An inferred lexical refinement is not equivalent to a user-confirmed lexical refinement.

For the initial experiment, prioritize explicit user clarification and manually validated observations.

## 9. Planned Implementation Pipeline

### Stage 1: Dataset exploration

Status: Initial inspection completed.

- Inspect schema.
- Inspect example utterances.
- Examine annotation values.
- Identify possible conversation boundaries.

### Stage 2: Conversation reconstruction

Status: Current next step.

Group sequential utterances into candidate conversations.

Initial proposed rule:

- Start a new conversation when UtterranceId equals 0.
- Preserve the original dataset row index.
- Verify that utterance IDs are sequential.
- Check whether TurnId and Role are consistent with expected conversation structure.
- Manually inspect reconstructed conversations.
- Avoid treating incomplete sample-boundary conversations as complete.

The first exploratory reconstruction should use approximately 1,000 utterances.

Sequential IDs alone do not conclusively validate conversation boundaries.

### Stage 3: Candidate feedback filtering

Identify user messages potentially indicating lexical clarification.

Initial keyword patterns may include:

```python
patterns = [
    "i meant",
    "what i meant",
    "i mean",
    "wrong word",
    "wrong term",
    "wrong wording",
    "should have said",
    "used the wrong",
    "i misspoke",
    "by that i mean",
    "not what i meant"
]
```

Do not restrict the search exclusively to dissatisfaction annotations, because users may voluntarily clarify their own wording.

Preserve the preceding conversation for each candidate.

Keyword matching is a preliminary filtering mechanism, not the final lexical-imprecision classifier.

Manually inspect candidate examples to estimate how frequently relevant lexical imprecision occurs.

### Stage 4: LLM-based feedback extraction

Pass relevant conversation history and user feedback to an LLM.

The model should determine whether the feedback explicitly indicates that an expression in the original user input did not accurately represent the user's intended meaning.

Potential structured output:

```json
{
    "lexical_imprecision": true,
    "original_expression": "discuss",
    "intended_expression": "negotiate",
    "context": "Obtaining a lower supplier price",
    "original_utterance_id": 0,
    "feedback_utterance_id": 2,
    "evidence": "No, I meant negotiate the price."
}
```

This is a proposed output schema and hypothetical example.

Exclude:

- Errors introduced by the assistant
- Factual corrections
- Changes in user preferences
- Requests for additional detail unrelated to lexical choice
- Cases with insufficient evidence

Manually validate initial extractions before allowing them to update memory.

### Stage 5: Persistent memory updates

Initially use a JSON file or another lightweight storage mechanism rather than a graph database.

A possible structure is:

```json
{
    "test_user": {
        "discuss": {
            "negotiate": {
                "used_wrong_score": 3,
                "contexts": [
                    "supplier pricing",
                    "salary adjustment",
                    "contract terms"
                ]
            }
        }
    }
}
```

Increment the score by one for each distinct, validated observation.

Store observation identifiers or provenance so that rerunning the pipeline does not count the same feedback multiple times.

Use synthetic user identifiers only for controlled experiments. Do not invent persistent user identities for WildFeedback records.

### Stage 6: Memory retrieval

When processing a new user input:

- Identify expressions that match previously observed expressions.
- Retrieve their associated lexical alternatives.
- Rank relevant observations using used_wrong_score.
- Include relevant contexts and evidence in the LLM prompt.
- Allow the LLM to consider whether the original expression accurately reflects the current intent.

Initially use exact word matching.

Lemmatization, phrase matching, semantic similarity, and graph-based retrieval can be added later.

### Stage 7: Evaluation

Compare two experimental conditions:

Baseline:
- Same LLM
- Same user input
- Same available conversation context
- No retrieved personalized lexical memory

Memory-augmented condition:
- Same LLM
- Same user input
- Same available conversation context
- Retrieved personalized lexical memory

Potential evaluation metrics:

- Lexical-imprecision detection precision and recall
- Original-expression extraction accuracy
- Intended-expression extraction accuracy
- Intent interpretation accuracy
- False positive rate when previously confused words are used correctly
- Effect of memory retrieval on interpretation
- Effect of different score-based retrieval strategies

Prevent data leakage by ensuring that only observations occurring before the evaluation input are available to the memory system.

Evaluation methodology and ground-truth annotation procedures are not finalized.

## 10. Development Environment

I am working on Windows using WSL Ubuntu and VS Code with the Codex extension.

The intended project directory is:

```text
~/hci_lab/intentLegit/lexical_memory/
```

Verify the actual directory and existing files before making changes.

Python virtual environment:

```text
.venv/
```

Initial dependencies:

```text
datasets
pandas
openai
python-dotenv
```

Suggested project structure:

```text
lexical_memory/
    AGENTS.md
    RESEARCH_NOTES.md
    inspect_data.py
    reconstruct_conversations.py
    extract_feedback.py
    memory.py
    retrieve.py
    evaluate.py
    memory.json
    .env
    .gitignore
    .venv/
```

This is a proposed structure. Not all files have been created yet.

Do not create every file immediately.

Keep API keys in environment variables and do not commit .env files or expose credentials.

Avoid making unnecessary paid API calls during initial dataset exploration.

## 11. How I Want You to Assist Me

I am a psychology and computer science double major working on an HCI research project. I want to understand both the technical implementation and the research methodology.

Please follow these guidelines:

- Guide me through the project one step at a time.
- Do not implement the entire pipeline at once.
- Explain what each important part of the code does.
- Explain why each step is necessary for the research.
- Distinguish programming decisions from research methodology decisions.
- Explain assumptions and limitations rather than silently making decisions.
- Inspect existing files before overwriting or restructuring them.
- Prefer simple, interpretable implementations before introducing complex frameworks.
- Do not introduce graph databases, embedding models, or unnecessary dependencies prematurely.
- Clearly distinguish verified dataset findings from hypotheses.
- Do not fabricate dataset examples, results, user identifiers, or research findings.
- Label hypothetical examples explicitly.
- Ask before making major architectural decisions or running large or costly experiments.
- Help me understand errors instead of simply fixing them without explanation.
- Maintain reproducibility by documenting dataset configurations, sample sizes, prompts, model versions, and experimental parameters.
- Keep research notes documenting findings, unresolved questions, and implementation decisions.

When introducing a new implementation step, explain:

1. What we are trying to accomplish.
2. Why it matters for the research.
3. How the proposed implementation works.
4. What each important section of code does.
5. How to run and verify it.
6. What limitations or assumptions remain.

## 12. Immediate Next Task

I have successfully inspected the first 200 utterances from WildFeedback.

My next task is to reconstruct candidate conversations from sequential utterances.

Please first inspect my existing project files and dataset inspection script.

Then help me:

1. Understand how to reconstruct conversations using UtterranceId resets.
2. Implement a small conversation reconstruction script.
3. Validate the reconstruction on approximately 1,000 utterances.
4. Manually inspect several reconstructed conversations.
5. Identify any inconsistencies in the reconstruction rule.

Do not proceed to LLM extraction, memory scoring, or graph construction until we have reviewed the reconstruction results together.