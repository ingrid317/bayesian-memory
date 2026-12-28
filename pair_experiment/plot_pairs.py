"""Offline pair-level grid and history plots using earlier-turn evidence."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sensitivity_analysis"))
import analysis as study


def calculate(records):
    groups = defaultdict(list)
    seen = set()
    for r in records:
        key = (r["conversation_index"], r["pair_id"])
        turn = key + (r["turn_position"],)
        if turn in seen:
            raise ValueError(f"Duplicate pair on turn {turn}")
        seen.add(turn)
        if r["is_error"] is None:
            continue
        if r["is_error"] is not (r["intended_expression"] != r["observed_expression"]):
            raise ValueError(r["example_id"])
        groups[key + (r["intended_expression"],)].append(r)

    checkpoints = defaultdict(list)
    for group in groups.values():
        group.sort(key=lambda r: r["turn_position"])
        for target in group:
            past = [r for r in group if r["turn_position"] < target["turn_position"]
                    and r["evidence_position"] < target["turn_position"]]
            for n in study.CHECKPOINTS:
                if n > len(past):
                    break
                x = sum(r["is_error"] for r in past[:n])
                for m,k,a,b in study.GRID + ([study.RAW] if n else []):
                    ci = study.interval(a+x,b+n-x,.95) if k else {}
                    checkpoints[n,study.label(a,b),m,k].append(dict(
                        label=int(target["is_error"]), estimate=(x+a)/(n+k),
                        lower=ci.get("lower"), upper=ci.get("upper")))
    overall = [dict(n=n,method=t,prior_mean=m,strength=k,**study.metrics(items))
               for (n,t,m,k),items in checkpoints.items()]
    ns = sorted({r["n"] for r in overall})
    sparse = []
    for method in dict.fromkeys(r["method"] for r in overall):
        rows = [r for r in overall if r["method"] == method and r["n"] in study.SPARSE]
        if rows:
            sparse.append(dict(method=method, prior_mean=rows[0]["prior_mean"],
                strength=rows[0]["strength"], **{key:mean(r[key] for r in rows)
                if rows[0][key] is not None else None for key in ("mae","rmse","brier","bias","width")}))
    if not sparse:
        raise ValueError("No scored target has earlier evidence for the same pair and direction.")
    return overall,sparse,ns


def main(dataset):
    folder = HERE / dataset
    with (folder/"observations.jsonl").open(encoding="utf-8-sig") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    overall,sparse,ns = calculate(records)
    study.OUT = folder/"sensitivity"
    study.OUT.mkdir(exist_ok=True)
    study.save(study.OUT/"overall.csv",overall)
    study.save(study.OUT/"sparse.csv",sparse)
    study.plots(overall,sparse,ns)
    print(dataset, "(history size, targets, errors)", sorted(
        (r["n"],r["cases"],r["errors"]) for r in overall if r["method"]=="Beta(1,4)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=["astra","pilot"],default="astra")
    parser.add_argument("--usage", action="store_true", help="Plot reviewed second-pass observations")
    args = parser.parse_args()
    main(args.dataset + ("/usage" if args.usage else ""))
