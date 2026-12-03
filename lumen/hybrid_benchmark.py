"""LUM-010: live, single-host hybrid routing benchmark with typed requests."""
import argparse
import datetime
import hashlib
import json
import random
import re
import statistics
import time
from pathlib import Path
from lumen import inference_benchmark as b
from lumen import quality_benchmark as q

SMALL, LARGE = tuple(q.MODELS)
POLICIES = ("small_only", "large_only", "model_select", "hybrid")
SEED = 1010
UNKNOWN = "UNKNOWN"


def corpus():
    rows = []
    def add(category, kind, prompt, expected):
        rows.append({"id": "T%03d" % (len(rows)+1), "category": category,
                     "kind": kind, "prompt": prompt, "expected": expected})
    for a, op, c, expected in [(87,"+",146,"233"), (321,"-",197,"124"),
                               (43,"*",27,"1161"), (19,"*",38,"722"),
                               (71,"-",96,"-25"), (805,"+",219,"1024"),
                               (127,"*",16,"2032"), (90,"-",90,"0")]:
        add("arithmetic", "structured", f"CALCULATE: {a} {op} {c}\nReturn only the integer.", expected)
    for op, word, expected in [("UPPER","granite","GRANITE"), ("UPPER","orchid","ORCHID"),
                               ("LOWER","TIGER","tiger"), ("LOWER","COPPER","copper"),
                               ("REVERSE","planet","tenalp"), ("REVERSE","harbor","robrah"),
                               ("UPPER","saffron","SAFFRON"), ("REVERSE","velvet","tevlev")]:
        add("instruction", "structured", f"{op}: {word}\nReturn only the transformed word.", expected)
    for record, field, expected in [
        ({"site":"Leiria","code":"X17"},"code","X17"),
        ({"site":"Viseu","code":"R82"},"site","Viseu"),
        ({"status":"open","id":"B12"},"status","open"),
        ({"owner":"Alex","code":"C81"},"owner","Alex"),
        ({"region":"north","status":"closed"},"status","closed"),
        ({"site":"Lagos","code":"A51"},"owner",UNKNOWN),
        ({"site":"Faro","owner":"Sam"},"code",UNKNOWN),
        ({"region":"south","id":"J07"},"date",UNKNOWN),
    ]:
        add("extraction", "structured", "RECORD: "+json.dumps(record)+"\nFIELD: "+field+
            "\nReturn only the field value, or UNKNOWN if absent.", expected)
    natural = {
        "logic": [
            ("Every violin is an instrument. Not every instrument is a violin. Is a violin an instrument?","yes"),
            ("All permits are dated. This document is dated. Must it be a permit?","no"),
            ("No buses are bicycles. Vehicle K is a bus. Can K be a bicycle?","no"),
            ("If the server is down, the page fails to load. The page loaded. Is the server down?","no"),
            ("Eli is before Jo in a queue. Jo is before Max. Is Eli before Max?","yes"),
            ("Exactly one of red and green lights is on. Red is off. Is green on?","yes"),
            ("Some writers are cooks. Must every cook be a writer?","no"),
            ("If A is true, B is true. B is true. Must A be true?","no"),
            ("No X is Y. Every Z is X. Can a Z be Y?","no"),
            ("A bag contains only blue and green cards. A card drawn is not blue. Is it green?","yes"),
            ("All three keys fit the lock. The silver key is one of the three. Does it fit?","yes"),
            ("Marta has more coins than Ana; Ana has more than Rui. Does Rui have more than Marta?","no"),
        ],
        "comprehension": [
            ("The hall opens at noon, but the concert begins at 14:00. When does the concert begin?","14:00"),
            ("The parcel went to the old office first, then reached the new office. Where did it end up?","new office"),
            ("The blue folder was rejected; the green folder was approved. Which color was approved?","green"),
            ("The first bus was full, so they took the tram. What did they take?","tram"),
            ("The library opens on Tuesday, not Monday. On which day does it open?","Tuesday"),
            ("The delivery was delayed by snow, not traffic. What caused the delay?","snow"),
            ("The shop moved from number 12 to number 31. What is the new number?","31"),
            ("Jo paid in cash although the terminal worked. How did Jo pay?","cash"),
            ("The appointment was cancelled, and no new date was set. What is the new date?",UNKNOWN),
            ("The note says a guest arrived, but gives no name. What is the guest's name?",UNKNOWN),
            ("The train stopped at a station whose name is not stated. What is its name?",UNKNOWN),
            ("The workshop was postponed to Friday because of a power cut. What day is the workshop now?","Friday"),
        ],
        "extraction": [
            ("Email: The subject is Annual review. The sender is Iris. What is the subject?","Annual review"),
            ("Shipment note: parcel V24 is ready; parcel U73 is delayed. Which parcel is ready?","V24"),
            ("Meeting note: Room 6 is reserved for 10:00. Which room number is reserved?","6"),
            ("Invoice note: currency EUR, amount 72, reference D36. What is the currency?","EUR"),
            ("A message says the delivery is to Sintra on Saturday. Which city?","Sintra"),
            ("The revised ticket is H42; the cancelled ticket is H41. Give the revised ticket.","H42"),
            ("The report lists three desks and seven chairs. How many chairs?","7"),
            ("A contact entry says name=Robin and town=Tomar. What is the telephone number?",UNKNOWN),
            ("A note states that an invoice was sent but gives no amount. What was its amount?",UNKNOWN),
            ("The approved code is N55, while the draft code is M54. Which is approved?","N55"),
            ("A booking states the venue is Hall A, but gives no date. What is the date?",UNKNOWN),
            ("The record states department=quality and status=pending. What is the status?","pending"),
        ],
    }
    for category, items in natural.items():
        for prompt, expected in items:
            add(category, "natural", prompt+" Return only the answer (UNKNOWN if not stated or inferable).", expected)
    assert len(rows) == 60 and len({r["prompt"] for r in rows}) == 60
    return rows


def deterministic(prompt):
    """Recognize only bounded explicit commands; never execute arbitrary code."""
    if len(prompt) > 2048:
        return None
    m = re.fullmatch(r"CALCULATE: (-?\d{1,6}) ([+*\-]) (-?\d{1,6})\nReturn only the integer\.", prompt)
    if m:
        a, op, c = m.groups()
        a, c = int(a), int(c)
        return str({"+": a+c, "-": a-c, "*": a*c}[op])
    m = re.fullmatch(r"(UPPER|LOWER|REVERSE): ([A-Za-z]{1,100})\nReturn only the transformed word\.", prompt)
    if m:
        op, word = m.groups()
        return {"UPPER": word.upper(), "LOWER": word.lower(), "REVERSE": word[::-1]}[op]
    m = re.fullmatch(r"RECORD: ([^\n]+)\nFIELD: ([a-z_]{1,40})\nReturn only the field value, or UNKNOWN if absent\.", prompt)
    if m:
        try:
            record = json.loads(m.group(1))
        except (ValueError, RecursionError):
            return None
        if not isinstance(record, dict) or any(not isinstance(v, str) for v in record.values()):
            return None
        return record.get(m.group(2), UNKNOWN)
    return None


def route(policy, category, prompt):
    if policy == "small_only":
        return SMALL, None
    if policy == "large_only":
        return LARGE, None
    if policy == "hybrid":
        answer = deterministic(prompt)
        if answer is not None:
            return "deterministic", answer
    if policy in ("model_select", "hybrid"):
        return (LARGE if category in ("arithmetic", "logic", "comprehension") else SMALL), None
    raise ValueError("Unknown policy")


def score(row, answer):
    strict = answer.strip() == row["expected"]
    if row["kind"] == "structured":
        return strict, strict
    def norm(s):
        return re.sub(r"\s+", " ", s.strip().casefold()).removesuffix(".").strip()
    return strict, norm(answer) == norm(row["expected"])


def reset_models():
    loaded = b.get_json("/api/ps")["models"]
    allowed = set(q.MODELS.values())
    if any(m.get("digest") not in allowed for m in loaded):
        raise RuntimeError("Other models are loaded; stop them yourself before this benchmark")
    for model in q.MODELS:
        q.unload(model)
    if b.get_json("/api/ps")["models"]:
        raise RuntimeError("Model unload not confirmed; stop rather than risk RAM pressure")


def run_policy(policy, rows, router=route):
    start = time.perf_counter()
    result = {"policy": policy, "trials": [], "errors": [], "model_switches": 0,
              "model_activations": 0, "total_elapsed_ms": None}
    active = None
    try:
        reset_models()
        for row in rows:
            tick = time.perf_counter()
            # Expected answer is never passed to route or to the LLM.
            engine, answer = router(policy, row["category"], row["prompt"])
            meta = {**row, "engine": engine}
            try:
                if engine != "deterministic":
                    if active != engine:
                        if active is not None:
                            q.unload(active)
                            result["model_switches"] += 1
                        if b.get_json("/api/ps")["models"]:
                            raise RuntimeError("Unexpected resident model; cannot safely switch")
                        active = engine
                        result["model_activations"] += 1
                    generation = b.generate(engine, row["prompt"], None)
                    answer = generation["answer"]
                else:
                    generation = {}
                strict, correct = score(row, answer)
                result["trials"].append({**meta, "answer": answer, "strict": strict,
                    "correct": correct, "abstained": answer.strip().casefold() == UNKNOWN.casefold(),
                    "request_ms": (time.perf_counter()-tick)*1000, "generation": generation})
            except Exception as exc:
                result["trials"].append({**meta, "error": str(exc),
                                         "request_ms": (time.perf_counter()-tick)*1000})
                result["errors"].append(str(exc))
                break
            if len(result["trials"]) % 10 == 0:
                print(f"{policy}: {len(result['trials'])}/{len(rows)}", flush=True)
    except Exception as exc:
        result["errors"].append(str(exc))
    finally:
        try:
            reset_models()
        except Exception as exc:
            result["errors"].append("cleanup: "+str(exc))
        result["total_elapsed_ms"] = (time.perf_counter()-start)*1000
    return result


def summarize(result, rows):
    n = len(rows)
    ok = [r for r in result["trials"] if "error" not in r]
    answered = [r for r in ok if not r["abstained"]]
    unknown_expected = sum(r["expected"] == UNKNOWN for r in rows)
    return {"expected": n, "completed": len(ok), "correct": sum(r["correct"] for r in ok),
            "accuracy_all": sum(r["correct"] for r in ok)/n,
            "strict_correct": sum(r["strict"] for r in ok),
            "deterministic_requests": sum(r["engine"] == "deterministic" for r in ok),
            "llm_requests": sum(r["engine"] != "deterministic" for r in ok),
            "coverage": len(answered)/n,
            "correct_among_answered": sum(r["correct"] for r in answered)/len(answered) if answered else None,
            "expected_unknown": unknown_expected,
            "correct_abstentions": sum(r["abstained"] and r["correct"] for r in ok),
            "incorrect_abstentions": sum(r["abstained"] and not r["correct"] for r in ok),
            "median_request_ms": statistics.median(r["request_ms"] for r in ok) if ok else None,
            "total_elapsed_ms": result["total_elapsed_ms"],
            "model_switches": result["model_switches"], "model_activations": result["model_activations"]}


def save(path, report):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def benchmark(out):
    rows = corpus()
    random.Random(SEED).shuffle(rows)
    order = list(POLICIES)
    random.Random(SEED+1).shuffle(order)
    report = {"experiment": "LUM-010", "status": "INCOMPLETE",
              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "corpus_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
              "seed": SEED, "policy_order": order, "options": b.OPTIONS,
              "models": {}, "policies": [], "summary": {}, "errors": [], "energy_joules": None,
              "limitations": ["Typed task category supplied to selector; no automatic intent classification",
                              "New synthetic corpus deliberately includes structured operations; not representative of general requests",
                              "One fixed randomized policy order, one device and one run per policy",
                              "Timings include model unloading/loading; uncontrolled OS cache and background load",
                              "No confidence estimator or general abstention guarantee; UNKNOWN is a limited response",
                              "No energy measurement; not an external holdout or general quality benchmark"]}
    try:
        report["ollama_version"] = b.get_json("/api/version")
        if report["ollama_version"]["version"] != "0.40.19":
            raise ValueError("Wrong Ollama version")
        for model, digest in q.MODELS.items():
            identity = b.model_info(model)
            if identity["digest"] != digest:
                raise ValueError("Wrong model digest: "+model)
            report["models"][model] = identity
        for policy in order:
            print("Starting "+policy, flush=True)
            result = run_policy(policy, rows)
            report["policies"].append(result)
            report["summary"][policy] = summarize(result, rows)
            save(out, report)
            if result["errors"]:
                raise RuntimeError("Policy incomplete: "+policy)
        for model, digest in q.MODELS.items():
            if b.model_info(model)["digest"] != digest:
                raise ValueError("Model digest changed")
        if all(s["completed"] == len(rows) for s in report["summary"].values()):
            report["status"] = "COMPLETE"
    except Exception as exc:
        report["errors"].append(str(exc))
    save(out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("lum-010.json"))
    parser.add_argument("--corpus-only", action="store_true")
    args = parser.parse_args()
    if args.corpus_only:
        save(args.out, corpus())
        return 0
    report = benchmark(args.out)
    print(json.dumps({"status": report["status"], "summary": report["summary"],
                      "errors": report["errors"]}, indent=2))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
