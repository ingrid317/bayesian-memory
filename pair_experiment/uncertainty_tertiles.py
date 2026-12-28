"""Beta(1,9) uncertainty tertiles for real outcomes and simulated rates."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.special import betaincinv
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE / "uncertainty_beta19"


def estimate(key, n, errors, reference, simulated):
    a, b = 1+errors, 9+n-errors
    lo, hi = betaincinv(a,b,[.025,.975])
    pred = a/(a+b)
    return dict(target=key, n=n, errors=errors, estimate=pred,
                reference_type="true_rate" if simulated else "outcome",
                reference=reference, lower=lo, upper=hi, width=hi-lo,
                absolute_error=abs(pred-reference),
                covered=int(lo<=reference<=hi) if simulated else None)


def wild():
    with (HERE/"astra/usage/observations.jsonl").open(encoding="utf8") as f:
        data = [r for r in map(json.loads,f) if r["is_error"] is not None]
    for r in data:
        history = [s for s in data if s["evidence_position"] < r["turn_position"]
                   and all(s[k]==r[k] for k in ("conversation_index","pair_id","intended_expression"))]
        yield estimate(r["example_id"],len(history),sum(s["is_error"] for s in history),
                       int(r["is_error"]),False)


def synthetic():
    path = HERE.parent/"used_wrong_score_test/synthetic_experiment/sensitivity_analysis/analysis.py"
    spec = importlib.util.spec_from_file_location("synthetic_design",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for held in (True,False):
        keys,counts,truth = module.histories(held)
        rows = [estimate(json.dumps(key),n,int(counts[i,n]),float(truth[i]),True)
                for i,key in enumerate(keys) for n in module.PLAN["checkpoints"]]
        yield ("held_out" if held else "development"),rows


def save(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],restval="NA")
        writer.writeheader()
        writer.writerows(rows)


def summarize(name,rows):
    path=OUT/name
    path.mkdir(parents=True,exist_ok=True)
    low,high=np.quantile([r["width"] for r in rows],[1/3,2/3])
    for r in rows:
        r["level"]="Low" if r["width"]<=low else "Medium" if r["width"]<=high else "High"
    save(path/"estimates.csv",rows)
    def metrics(label,group):
        result=dict(group=label,N=len(group))
        if group:
            w=np.array([r["width"] for r in group])
            e=np.array([r["absolute_error"] for r in group])
            rho=spearmanr(w,e).statistic if len(w)>1 and np.ptp(w) and np.ptp(e) else "NA"
            result.update(mean_width=w.mean(),MAE=e.mean(),RMSE=np.sqrt(np.mean(e**2)),
                          coverage=np.mean([r["covered"] for r in group]) if group[0]["covered"] is not None else "NA",
                          spearman=rho)
        return result
    table=[metrics(k,[r for r in rows if r["level"]==k]) for k in ("Low","Medium","High")]
    table.append(metrics("Overall",rows))
    by_n=[metrics(n,[r for r in rows if r["n"]==n]) for n in sorted({r["n"] for r in rows})]
    save(path/"summary.csv",table)
    save(path/"by_history_size.csv",by_n)
    save(path/"cutoffs.csv",[dict(q1=low,q2=high)])
    print(name,low,high)
    if name!="development":
        print((path/"summary.csv").read_text())
        print([(r["group"],r["N"],str(r["spearman"])[:8]) for r in by_n])


if __name__=="__main__":
    summarize("wildfeedback",list(wild()))
    all_rows=[]
    for name,rows in synthetic():
        summarize(name,rows)
        all_rows.extend(rows)
    summarize("synthetic_all",all_rows)
