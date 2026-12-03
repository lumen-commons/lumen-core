"""LUM-009: paired, objective small-model quality benchmark on one host."""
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

MODELS = {
    "qwen2.5:0.5b": "a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67",
    "qwen2.5:1.5b": "65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b",
}
CATEGORIES = ("arithmetic", "logic", "extraction", "comprehension", "instruction")
SEED = 907


def corpus():
    rows = []
    def add(category, difficulty, question, answer):
        rows.append({"id": "%s-%02d" % (category, 1 + sum(r["category"] == category for r in rows)),
                     "category": category, "difficulty": difficulty,
                     "prompt": question, "expected": answer})
    # Five examples per operation/template; answers calculated from the data.
    for i, (a, c) in enumerate([(12, 7), (38, 15), (64, 29), (91, 48), (103, 56)]):
        for op, value in [("+", a+c), ("-", a-c), ("*", a*c)]:
            add("arithmetic", "basic" if op != "*" else "harder",
                f"Calculate {a} {op} {c}. Reply only with the integer.", str(value))
        add("arithmetic", "harder", f"Calculate ({a} + {c}) * 3 - {c}. Reply only with the integer.", str((a+c)*3-c))
    logic = [
        ("All sparrows are birds. Pip is a sparrow. Is Pip a bird?", "yes"),
        ("No reptiles are mammals. A snake is a reptile. Is it a mammal?", "no"),
        ("All squares are rectangles. Is every rectangle necessarily a square?", "no"),
        ("Some painters are teachers. Must all painters be teachers?", "no"),
        ("Every member has a badge. Lina is a member. Does Lina have a badge?", "yes"),
        ("If the alarm is on, a light flashes. The alarm is on. Does a light flash?", "yes"),
        ("If it rains, the ground gets wet. The ground is wet. Must it have rained?", "no"),
        ("Ana is taller than Ben. Ben is taller than Cal. Is Ana taller than Cal?", "yes"),
        ("Mia is older than Leo. Leo is older than Eva. Is Eva older than Mia?", "no"),
        ("A box contains only red balls. Is a randomly selected ball from it red?", "yes"),
        ("Exactly one of P and Q is true. P is false. Is Q true?", "yes"),
        ("Both P and Q must be true for R. P is false. Can R be true?", "no"),
        ("Every A is B and every B is C. Is every A a C?", "yes"),
        ("No A is B. X is A. Can X be B?", "no"),
        ("Some A are B. Some B are C. Does it follow that some A are C?", "no"),
        ("If the door is locked, entry is forbidden. Entry is permitted. Can the door be locked?", "no"),
        ("Only registered users can vote. Jo voted. Is Jo registered?", "yes"),
        ("The meeting is on Monday or Tuesday, not both. It is not Monday. Is it Tuesday?", "yes"),
        ("All members of team A wear blue. Kim wears blue. Must Kim belong to team A?", "no"),
        ("All A are B. No B is C. Can an A be a C?", "no"),
    ]
    for i, (q, a) in enumerate(logic):
        add("logic", "basic" if i < 10 else "harder", q + " Reply only yes or no.", a)
    records = [
        ("Mara", "Braga", "Tuesday", "K-104"), ("Ivo", "Porto", "Friday", "L-285"),
        ("Lina", "Faro", "Monday", "M-731"), ("Rui", "Aveiro", "Thursday", "N-492"),
        ("Eva", "Coimbra", "Wednesday", "P-608"),
    ]
    for name, city, day, code in records:
        text = f"Record: applicant={name}; destination={city}; departure={day}; reference={code}."
        for field, value in [("destination", city), ("departure", day), ("reference", code)]:
            add("extraction", "basic", f"{text} Extract the {field}. Reply only with its value.", value)
        add("extraction", "harder", f"Rejected: applicant=Tom; reference=Z-999. Approved: {text} Extract only the approved reference.", code)
    stories = [
        ("Nora", "museum", "bus", "rain"), ("Luis", "library", "train", "traffic"),
        ("Sara", "clinic", "taxi", "roadworks"), ("Omar", "station", "bicycle", "a flat tire"),
        ("Mina", "market", "tram", "a signal failure"),
    ]
    for name, place, vehicle, cause in stories:
        text = f"{name} planned to walk to the {place}, but used a {vehicle} instead. The trip was delayed because of {cause}. The appointment was moved from 9 to 11."
        for q, a, d in [
            ("Where was the appointment?", place, "basic"),
            ("What transport was actually used?", vehicle, "basic"),
            ("What caused the delay?", cause, "harder"),
            ("At what hour was the appointment finally scheduled? Reply with the integer hour.", "11", "harder"),
        ]:
            add("comprehension", d, text + " " + q + " Reply only with the answer.", a)
    for i, (word, code) in enumerate([("amber", "Q7"), ("cedar", "R2"), ("ivory", "S9"), ("maple", "T4"), ("pearl", "U6")]):
        add("instruction", "basic", f"Output exactly the following word in uppercase: {word}. No other text.", word.upper())
        add("instruction", "basic", f"Output exactly the code {code} followed by a colon and then the word {word}. No spaces or other text.", code+":"+word)
        add("instruction", "harder", f"Output exactly these two items in reverse order, separated by a comma with no spaces: {word}, {code}. No other text.", code+","+word)
        add("instruction", "harder", f"Output exactly the first letter of {word} in lowercase, a hyphen, then the last digit of {code}. No other text.", word[0]+"-"+code[-1])
    assert len(rows) == 100
    assert len({r["prompt"] for r in rows}) == 100
    return rows


def score(row, answer):
    strict = answer.strip() == row["expected"]
    # Instruction tasks require literal format, including casing and separators.
    if row["category"] == "instruction":
        return strict, strict
    def normalize(s):
        return re.sub(r"\s+", " ", s.strip().casefold()).removesuffix(".").strip()
    return strict, normalize(answer) == normalize(row["expected"])


def unload(model):
    with b.request("/api/generate", {"model": model, "keep_alive": 0, "stream": False}) as response:
        json.load(response)


def blocks(rows):
    # Stratified halves: ten items per category per half, then shuffle once.
    rng = random.Random(SEED)
    parts = [[], []]
    for category in CATEGORIES:
        group = [r for r in rows if r["category"] == category]
        rng.shuffle(group)
        parts[0].extend(group[:10])
        parts[1].extend(group[10:])
    for part in parts:
        rng.shuffle(part)
    return parts


def summarize(rows, trials):
    result = {}
    for model in MODELS:
        result[model] = {}
        for category in (*CATEGORIES, "all"):
            expected = sum(category == "all" or r["category"] == category for r in rows)
            selected = [r for r in trials if r["model"] == model and (category == "all" or r["category"] == category)]
            completed = [r for r in selected if "error" not in r]
            walls = [r["wall_ms"] for r in completed]
            result[model][category] = {
                "expected": expected, "completed": len(completed),
                "correct": sum(r["correct"] for r in completed),
                "accuracy_all": sum(r["correct"] for r in completed) / expected,
                "strict_correct": sum(r["strict"] for r in completed),
                "median_wall_ms": statistics.median(walls) if walls else None,
                "median_first_text_ms": statistics.median(r["first_text_ms"] for r in completed) if completed else None,
                "median_decode_tokens_per_second": statistics.median(r["decode_tokens_per_second"] for r in completed) if completed else None,
                "total_wall_ms": sum(walls),
            }
    return result


def benchmark():
    rows = corpus()
    report = {"experiment": "LUM-009", "status": "INCOMPLETE",
              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "corpus_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
              "options": b.OPTIONS, "seed": SEED, "model_identities": {}, "warmups": [],
              "trials": [], "errors": [], "energy_joules": None,
              "limitations": ["One machine; synthetic templated corpus; not a general quality measure",
                              "No power measurement or peak RAM sampling",
                              "AB/BA half blocks; no controlled context reset between requests",
                              "Conservative deterministic answer matcher; no free-text judge",
                              "All questions are development data; independent holdout needed before routing claims"]}
    try:
        version = b.get_json("/api/version")
        report["ollama_version"] = version
        if version["version"] != "0.40.19":
            raise ValueError("Ollama version differs from LUM-007A")
        for model, digest in MODELS.items():
            identity = b.model_info(model)
            if identity["digest"] != digest:
                raise ValueError("Unexpected digest for " + model)
            report["model_identities"][model] = identity
        for model in MODELS:
            unload(model)
        names = list(MODELS)
        for half, part in enumerate(blocks(rows)):
            for model in (names if half == 0 else list(reversed(names))):
                try:
                    other = next(m for m in names if m != model)
                    unload(other)
                    # Explicit warm-up is outside all scored trials.
                    warm = b.generate(model, "Reply only with the word ready.", "ready")
                    report["warmups"].append({"half": half, "model": model, **warm})
                    for row in part:
                        meta = {"model": model, "half": half, **row}
                        try:
                            result = b.generate(model, row["prompt"], row["expected"])
                            strict, correct = score(row, result["answer"])
                            report["trials"].append({**meta, **result, "strict": strict, "correct": correct})
                        except Exception as exc:
                            report["trials"].append({**meta, "error": str(exc)})
                    unload(model)
                except Exception as exc:
                    report["errors"].append({"model": model, "half": half, "error": str(exc)})
                    # Stop after model load/unload failure rather than risk concurrent RAM pressure.
                    raise
        for model, digest in MODELS.items():
            if b.model_info(model)["digest"] != digest:
                raise ValueError("Model changed during experiment")
    except Exception as exc:
        report["errors"].append({"error": str(exc)})
    finally:
        for model in report["model_identities"]:
            try:
                unload(model)
            except Exception as exc:
                report["errors"].append({"cleanup_model": model, "error": str(exc)})
    report["summary"] = summarize(rows, report["trials"])
    if (not report["errors"] and len(report["trials"]) == 200 and
            all("error" not in t for t in report["trials"])):
        report["status"] = "COMPLETE"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("lum-009.json"))
    parser.add_argument("--corpus-only", action="store_true", help="Export prompts and expected answers without inference")
    args = parser.parse_args()
    if args.corpus_only:
        report = corpus()
    else:
        report = benchmark()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.corpus_only:
        print(f"Exported {len(report)} prompts to {args.out}")
        return 0
    print(json.dumps({"status": report["status"], "summary": report["summary"], "errors": report["errors"]}, indent=2))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
