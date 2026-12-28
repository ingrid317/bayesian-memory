# also provides the load_page() function used by reconstr_convo.py.
import argparse
import json
from collections import Counter
from urllib.parse import urlencode
from urllib.request import urlopen

DATASET = "microsoft/WildFeedback"
CONFIG = "sat_dsat_annotation"
ROWS_URL = "https://datasets-server.huggingface.co/rows"

# 	Retrieves dataset rows from Hugging Face
def load_page(offset, length):
    """Read a bounded, ordered sample from the Hugging Face dataset viewer."""
    query = urlencode({
        "dataset": DATASET,
        "config": CONFIG,
        "split": "train",
        "offset": offset,
        "length": length,
    })
    with urlopen(f"{ROWS_URL}?{query}", timeout=30) as response:
        return json.load(response)

# 	Shortens long messages for readability, takes one convo message as arg, 
# returns a string of the first 180 characters of the message, with whitespace normalized and an ellipsis added if the message was truncated
def preview(value, limit=180):
    text = " ".join((value or "").split())
    return text[:limit] + ("…" if len(text) > limit else "")


def main():
    parser = argparse.ArgumentParser(description="Inspect a page of WildFeedback.")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--rows", type=int, default=100)
    args = parser.parse_args()
    if args.offset < 0 or not 1 <= args.rows <= 100:
        parser.error("--offset must be nonnegative and --rows must be 1–100")

    page = load_page(args.offset, args.rows)
    records = page["rows"]
    print(f"{DATASET} / {CONFIG} / train")
    print(f"Sample size: {len(records)} of {page['num_rows_total']:,} rows")
    print("\nSchema")
    for feature in page["features"]:
        print(f"  {feature['name']}: {feature['type']['dtype']}")

    print("\nFirst five sampled utterances")
    for record in records[:5]:
        row = record["row"]
        print(
            f"  Row {record['row_idx']} | turn {row['TurnId']} | "
            f"utterance {row['UtterranceId']} | {row['Role']} | "
            f"{preview(row['Content'])}"
        )

    print("\nCandidate conversation starts")
    starts = [
        record["row_idx"]
        for record in records
        if (record["row"]["TurnId"], record["row"]["UtterranceId"],
            record["row"]["Role"]) == (1, 0, "User")
    ]
    print(f"  Dataset row indices: {starts}")
    print(f"  Roles: {dict(Counter(record['row']['Role'] for record in records))}")

    print("\nUser utterances with a dissatisfaction annotation")
    for record in records:
        row = record["row"]
        if row["Role"] == "User" and row["Disatisfaction"]:
            print(
                f"  Row {record['row_idx']} | {row['State']} | "
                f"{row['Dissatisfaction-Justificiation']} | {preview(row['Content'])}"
            )


if __name__ == "__main__":
    main()
