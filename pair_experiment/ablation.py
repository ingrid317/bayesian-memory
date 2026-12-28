"""Binary misinterpretation ablation on common labeled Astra targets."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
from run import read, history, direction, infer

folder = Path(__file__).resolve().parent / "astra"


def load(name):
    return [json.loads(line) for line in (folder/name).read_text(encoding="utf8").splitlines()]


def evaluate():
    records = load("usage/observations.jsonl")
    priors = {r["example_id"]:r["probabilities"] for r in load("prior_estimates.jsonl")}
    saved = {r["example_id"]:r["used_wrong_score"] for r in read(folder/"earlier_turns.json")}
    results = []
    for r in records:
        eid, pid, obs = r["example_id"],r["pair_id"],r["observed_expression"]
        if r["is_error"] is None or eid not in priors:
            continue
        p = priors[eid]
        counts = history(records,r,within=True)
        bayes, raw = {}, {}
        n = 0
        for m in p:
            d = direction(pid,list(p),m,counts)
            total = d["error_count"]+d["correct_count"]
            n += total
            for channel,q in [(bayes,d["error_probability"]),
                              (raw,d["error_count"]/total if total else .5)]:
                channel[m] = {o:1-q if o==m else q for o in p}
        combined = infer(p,bayes,obs)["used_wrong_score"]
        if eid in saved and not math.isclose(combined,saved[eid],abs_tol=1e-12):
            raise ValueError(f"Check stored score {eid}")
        results.append(dict(example_id=eid, label=int(r["is_error"]),history_size=n,
            context=1-p[obs], history=infer(dict.fromkeys(p,.5),bayes,obs)["used_wrong_score"],
            empirical=infer(p,raw,obs)["used_wrong_score"], bayesian=combined))
    return results


if __name__ == "__main__":
    rows = evaluate()
    with (folder/"usage/ablation.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),sum(r["label"] for r in rows),sum(r["history_size"]>0 for r in rows))
    for model in ["context","history","empirical","bayesian"]:
        pairs = [(r[model],r["label"]) for r in rows]
        print(model,mean((p-y)**2 for p,y in pairs),
              mean(-math.log(p if y else 1-p) for p,y in pairs),
              mean((p>=.5)==y for p,y in pairs),sum(p==.5 for p,y in pairs))
