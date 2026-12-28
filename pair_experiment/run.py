"""Multi-turn WildFeedback experiment. Default execution is offline."""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import filtering as api
from bayesian_inference import infer


def dump(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def emit(path, rows):
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n"
                            for r in rows), encoding="utf8")
    temp.replace(path)


def normalize(text):
    # Preserve case since code symbols and technical terms can be case-sensitive.
    if not isinstance(text, str) or not text.strip() or "[MASK]" in text:
        raise ValueError("Invalid candidate or metadata")
    return " ".join(unicodedata.normalize("NFC", text).split())


def choice(index, candidates):
    if index is None:
        return None
    if type(index) is not int or index not in (0, 1):
        raise ValueError("Expected candidate index 0, 1 or null")
    return candidates[index]


def prepare(conv, observations):
    cid = conv["conversation_index"]
    turns = conv["utterances"]
    pos = {u["UtterranceId"]: j for j,u in enumerate(turns)}
    if len(pos) != len(turns):
        raise ValueError("Duplicate utterance ID")
    seen = set()
    previous = {}
    for item in sorted(observations, key=lambda x: pos[x["turn"]]):
        tid = item["turn"]
        j = pos[tid]
        user, agent = turns[j:j+2]
        span, quote = item["span"], item["agent_quote"]
        if (user["Role"] != "User" or agent["Role"] != "Agent" or not span.strip()
                or user["Content"].count(span) != 1 or not quote.strip() or quote not in agent["Content"]):
            raise ValueError(f"Invalid span or agent quote at {cid}/{tid}")
        ft, fq = item["feedback_turn"], item["feedback_quote"]
        if ft is not None:
            feedback = turns[pos[ft]]
            if pos[ft] <= j+1 or feedback["Role"] != "User" or not fq.strip() or fq not in feedback["Content"]:
                raise ValueError("Invalid feedback evidence")
        elif fq is not None:
            raise ValueError("Feedback quote needs a turn")
        related = item["related_turn"]
        if related is not None and (pos[related] >= j or turns[pos[related]]["Role"] != "User"):
            raise ValueError("Invalid related turn")
        if item["revision"] not in {"initial","continuation","correction","clarification","preference_change"}:
            raise ValueError("Invalid revision")
        if not isinstance(item["candidates"], list):
            raise ValueError("Expected candidate list")
        choices = [normalize(v) for v in item["candidates"]]
        if len(choices) != 2 or choices[0] == choices[1]:
            raise ValueError("Expected distinct alternatives")
        intended, observed = (choice(item[k], choices) for k in ("intended","observed"))
        pair = sorted(choices)
        pid = "P" + hashlib.sha256(json.dumps(pair).encode()).hexdigest()[:16]
        if (tid,pid) in seen:
            raise ValueError(f"Repeated pair at {cid}/{tid}")
        seen.add((tid,pid))
        eid = f"C{cid:03}_U{tid:03}_{pid}"
        error = None if None in (intended,observed) else intended != observed
        masked = user["Content"].replace(span,"[MASK]")
        if masked.count("[MASK]") != 1:
            raise ValueError("Expected one mask")
        base = dict(example_id=eid, pair_id=pid, candidate_expressions=pair,
                    context_category=normalize(item["context"]))
        record = dict(**base, conversation_index=cid, user_utterance_id=tid,
                      agent_utterance_id=agent["UtterranceId"], turn_position=j,
                      evidence_position=pos[ft] if ft is not None else j+1,
                      intended_expression=intended, observed_expression=observed,
                      is_error=error, outcome={None:"indeterminate",True:"error",False:"correct"}[error],
                      confusion_category=normalize(item["category"]), revision=item["revision"],
                      related_turn=related, previous_pair_example_id=previous.get(pid),
                      user_quote=span, agent_quote=quote, feedback_turn=ft, feedback_quote=fq,
                      basis=normalize(item["basis"]))
        previous[pid] = eid
        roles = {"User":"user","Agent":"assistant"}
        context = [dict(role=roles[t["Role"]],content=t["Content"]) for t in turns[:j]]
        yield record,dict(**base, conversation_context=context, masked_sentence=masked)


def history(records, target=None, within=False):
    counts = defaultdict(Counter)
    for r in records:
        if target:
            same = r["conversation_index"] == target["conversation_index"]
            if within:
                if not same or r["evidence_position"] >= target["turn_position"]:
                    continue
            elif same:
                continue
        if r["is_error"] is not None:
            counts[r["pair_id"],r["intended_expression"]][r["outcome"]] += 1
    return counts


def direction(pid, pair, intended, counts):
    n = counts[pid,intended]
    e,c = n["error"],n["correct"]
    return dict(pair_id=pid, intended_expression=intended,
                substitution_expression=next(v for v in pair if v != intended),
                error_count=e, correct_count=c, posterior_alpha=1+e, posterior_beta=4+c,
                error_probability=(1+e)/(5+e+c))


def score(records, priors, within=False):
    for r in records:
        obs = r["observed_expression"]
        eid = r["example_id"]
        if obs is None or eid not in priors:
            continue
        pair = r["candidate_expressions"]
        counts = history(records,r,within)
        stats = [direction(r["pair_id"],pair,m,counts) for m in pair]
        channel = {}
        for d in stats:
            m,q = d["intended_expression"], d["error_probability"]
            channel[m] = {m:1-q,d["substitution_expression"]:q}
        yield dict(example_id=eid, pair_id=r["pair_id"], directions=stats,
                   **infer(priors[eid],channel,obs))


def estimate_priors(inputs, folder, live):
    sys.path.insert(0,str(ROOT/"prior_scripts"))
    from common import request_for, MODEL
    from groq_client import Client
    from validation import validate
    cache = folder/"prior_cache"
    cache.mkdir(exist_ok=True)
    client = None
    for row in inputs:
        body, meta = request_for(row)
        path = cache/(meta["cache_key"]+".json")
        if not path.exists():
            if not live:
                continue
            if MODEL != api.DEFAULT_MODEL:
                raise SystemExit("Check Astra settings in prior_scripts/config.json")
            client = client or Client(Counter())
            result = client.predict(body,meta)
            if result["status"] != "success":
                raise SystemExit(result["error"])
            dump(path,dict(**meta,**result))
        result = read(path)
        validate(result["probabilities"],row["candidate_expressions"])
        yield result


def extract(conv, folder, live):
    prompt = (HERE/"prompt.txt").read_text(encoding="utf-8-sig")
    key = api.make_request_id("openai", api.DEFAULT_BASE_URL, api.DEFAULT_MODEL, prompt, conv)
    path = folder/(key+".json")
    if not path.exists():
        if not live:
            return None
        api.load_env_file(ROOT/".env")
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("Missing OPENAI_API_KEY")
        text,usage = api.send_annotation(os.environ["OPENAI_API_KEY"],api.DEFAULT_BASE_URL,
                                        api.DEFAULT_MODEL,prompt,conv,180)
        dump(path,dict(conversation_index=conv["conversation_index"],raw=text,usage=usage))
    return json.loads(read(path)["raw"])["observations"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--astra",action="store_true",help="Use separate Astra data instead of reviewed pilot")
    parser.add_argument("--extract",type=int,metavar="N",help="Enable paid extraction for first N conversations")
    parser.add_argument("--priors",action="store_true",help="Enable paid Astra prior estimation")
    args = parser.parse_args()
    if args.extract is not None and args.extract < 1:
        parser.error("N must be positive")
    live = args.extract is not None
    use_api_data = args.astra or live
    folder = HERE/("astra" if use_api_data else "pilot")
    folder.mkdir(exist_ok=True)
    raw = folder/"raw"
    raw.mkdir(exist_ok=True)
    manual = {} if use_api_data else read(HERE/"pilot_labels.json")
    records, inputs, processed = [], [], []
    for n,source in enumerate(read(ROOT/"reconstructed_conversations.json")["conversations"]):
        conv = api.make_model_input(source)
        cid = conv["conversation_index"]
        items = extract(conv,raw,live and n < args.extract) if use_api_data else manual.get(str(cid))
        if items is None:
            continue
        if cid in processed:
            raise ValueError("Duplicate conversation")
        processed.append(cid)
        try:
            for r,p in prepare(conv,items):
                records.append(r)
                inputs.append(p)
        except (KeyError,ValueError,TypeError,AttributeError) as exc:
            raise ValueError(f"Review annotation for conversation {cid} in {folder}: {exc}") from exc
    if not processed:
        raise SystemExit("No matching conversations. Use --extract 2 for a live Astra pilot.")
    pairs = {r["pair_id"]:r["candidate_expressions"] for r in records}
    dump(folder/"pair_registry.json",pairs)
    emit(folder/"observations.jsonl",records)
    emit(folder/"prior_inputs.jsonl",inputs)
    counts = history(records)
    emit(folder/"historical_likelihoods.jsonl",
         (direction(pid,pair,m,counts) for pid,pair in pairs.items() for m in pair))
    repeated = sum(v>1 for v in Counter(r["pair_id"] for r in records).values())
    summary = dict(conversations=processed, observations=len(records), pairs=len(pairs),
                   repeated_pairs=repeated, outcomes=Counter(r["outcome"] for r in records),
                   pairs_across_conversations=sum(len({r["conversation_index"] for r in records
                      if r["pair_id"]==pid})>1 for pid in pairs))
    print(summary)
    dump(folder/"summary.json",summary)
    estimates = list(estimate_priors(inputs,folder,args.priors))
    emit(folder/"prior_estimates.jsonl",estimates)
    priors = {r["example_id"]:r["probabilities"] for r in estimates}
    for mode in ("cross_conversation","earlier_turns"):
        results = list(score(records,priors,mode=="earlier_turns"))
        dump(folder/(mode+".json"),results)
        print(mode,len(results),"scored")
    print("Outputs:",folder)


if __name__ == "__main__":
    main()

