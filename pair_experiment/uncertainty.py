"""Conditional error-rate uncertainty relative to the Beta(1,4) prior."""
import csv, json
from pathlib import Path
from statistics import mean
from scipy.special import betaincinv

folder = Path(__file__).resolve().parent / "astra/usage"


def width(e, c):
    lo, hi = betaincinv(1+e, 4+c, [.025, .975])
    return float(hi-lo)


def main():
    with (folder/"observations.jsonl").open(encoding="utf8") as f:
        records = [r for r in map(json.loads,f) if r["is_error"] is not None]
    baseline = width(0,0)
    groups = {name: [] for name in ("Low","Medium","High","Overall")}
    for r in records:
        past = [s for s in records if s["evidence_position"] < r["turn_position"]
                and all(s[k]==r[k] for k in ("conversation_index","pair_id","intended_expression"))]
        n = len(past)
        e = sum(s["is_error"] for s in past)
        w = width(e,n-e)
        level = "Low" if w < baseline else "High" if w > baseline else "Medium"
        item = w, (1+e)/(5+n)-r["is_error"]
        groups[level].append(item)
        groups["Overall"].append(item)
    with (folder/"uncertainty.csv").open("w",newline="",encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(["level","N","mean_width","MAE","RMSE","coverage"])
        for level,items in groups.items():
            values = [mean(w for w,d in items),mean(abs(d) for w,d in items),
                      mean(d*d for w,d in items)**.5] if items else [None]*3
            print(level,len(items),values)
            out.writerow([level,len(items),*values,"N/A"])


if __name__ == "__main__":
    main()
