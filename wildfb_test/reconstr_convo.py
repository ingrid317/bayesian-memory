'''
Transform individual dataset rows into complete, structured conversations. then puts it into reconstructed_conversations.json.

WildFeedback stores individual utterances as rows. 
However, identifying lexical imprecision requires examining how a user's wording changes 
throughout a conversation.

- Downloads dataset rows using inspect_data.py.
- Groups consecutive utterances into conversations.
- Identifies a new conversation whenever UtterranceId == 0.
- Checks that dataset rows are sequential.
- Redacts certain credential-like strings.
- Saves reconstructed conversations into JSON.
'''
import argparse
import json
import re
from pathlib import Path

from inspect_data import CONFIG, DATASET, load_page


PAGE_SIZE = 100
# matches strings that look like credentials, e.g., "api_key = '
ASSIGNED_SECRET = re.compile(
    r"(?i)(\b[\w-]*(?:api[_-]?key|access[_-]?token|secret|password)"
    r"[\w-]*\s*[:=]\s*['\"]?)[A-Za-z0-9._-]{12,}"
)

# 	Masks potential credentials.
def redact_secrets(text):
    return ASSIGNED_SECRET.sub(r"\1[REDACTED]", text)

# 	Formats conversations for JSON storage.
def export_conversations(conversations):
    grouped = []
    for number, records in enumerate(conversations, start=1):
        utterances = []
        for record in records:
            utterance = {"dataset_row_index": record["row_idx"]}
            utterance.update({
                key: redact_secrets(value) if isinstance(value, str) else value
                for key, value in record["row"].items()
            })
            utterances.append(utterance)

        grouped.append({
            "conversation_index": number,
            "dataset_row_start": records[0]["row_idx"],
            "dataset_row_end": records[-1]["row_idx"],
            "utterances": utterances,
        })

    return {
        "dataset": DATASET,
        "config": CONFIG,
        "split": "train",
        "boundary_rule": "A new candidate conversation starts when UtterranceId is 0.",
        "content_redaction": (
            "Credential-like assignments in string fields are replaced with [REDACTED]."
        ),
        "conversations": grouped,
    }

# Groups dataset rows into conversations.
def load_conversations(conversation_limit):
    """Load complete conversations, using UtterranceId == 0 as a boundary."""
    conversations = []
    current = []
    offset = 0
    expected_row_idx = 0

    while len(conversations) < conversation_limit:
        page = load_page(offset, PAGE_SIZE)
        records = page["rows"]
        if not records:
            break

        for record in records:
            row_idx = record["row_idx"]
            row = record["row"]

            if row_idx != expected_row_idx:
                raise ValueError(
                    f"Expected dataset row {expected_row_idx}, got {row_idx}"
                )
            expected_row_idx += 1

            if row["UtterranceId"] == 0:
                if current:
                    conversations.append(current)
                    if len(conversations) == conversation_limit:
                        return conversations
                current = []

            if current or row["UtterranceId"] == 0:
                current.append(record)

        offset += len(records)

        if offset >= page["num_rows_total"]:
            break

    # The final group is not known to be complete unless another reset was seen.
    return conversations


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct complete WildFeedback conversations."
    )
    parser.add_argument(
        "--conversations",
        type=int,
        default=5,
        help="number of complete conversations to load (default: 5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("conversation_analysis/reconstructed_conversations.json"),
        help="JSON output path (default: conversation_analysis/reconstructed_conversations.json)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing output file",
    )
    args = parser.parse_args()
    if args.conversations < 1:
        parser.error("--conversations must be at least 1")
    if args.output.exists() and not args.overwrite:
        parser.error(
            f"output file already exists: {args.output}; use --overwrite to replace it"
        )

    conversations = load_conversations(args.conversations)
    print(f"Requested: {args.conversations} complete conversations")
    print(f"Retrieved: {len(conversations)} complete conversations")

    if len(conversations) < args.conversations:
        print(
            "The sample ended before another UtterranceId reset confirmed "
            "the final conversation boundary."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        json.dump(export_conversations(conversations), output_file, indent=2, ensure_ascii=False)
        output_file.write("\n")

    print(f"Saved grouped conversations to {args.output}")


if __name__ == "__main__":
    main()