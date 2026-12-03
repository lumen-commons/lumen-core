"""LUM-011: new bilingual document-style workload; one local resident model."""
import argparse
import datetime
import hashlib
import json
import random
import re
import statistics
import time
from pathlib import Path
from lumen import hybrid_benchmark as h
from lumen import task_dispatch as d

POLICIES = ("llm_only", "hybrid")
SEED = 1101
# Synthetic authored examples; separate from LUM-010, not an external blinded dataset.
# Each row contains an explicit answer contract used identically by both policies.
DATA = [
    ("pt","calculation","Calcula 247 + 389","636"),
    ("en","calculation","Calculate 832 - 497","335"),
    ("pt","calculation","Quanto é 12,5% de 240?","30"),
    ("en","calculation","What is 7.5% of 360?","27"),
    ("pt","calculation","Calcule 28 × 17.","476"),
    ("en","calculation","Calculate -18 * 7","-126"),
    ("pt","calculation","Num serviço foram concluídas 18 de 24 auditorias. Quantas faltam?","6"),
    ("en","calculation","A team received 43 reports and closed 19. How many remain open?","24"),
    ("pt","transform","Converte para maiúsculas \"revisão anual\"","REVISÃO ANUAL"),
    ("en","transform","Convert to lowercase \"QUALITY REVIEW\"","quality review"),
    ("pt","transform","Converta para minúsculas \"AÇÃO CORRETIVA\".","ação corretiva"),
    ("en","transform","Uppercase \"pending approval\"","PENDING APPROVAL"),
    ("pt","transform","Extrai o campo \"estado\" de {\"id\":\"A82\",\"estado\":\"validado\"}","validado"),
    ("en","transform","Extract field \"owner\" from {\"owner\":\"Lee\",\"unit\":\"North\"}","Lee"),
    ("pt","transform","Extrai o campo \"prazo\" de {\"id\":\"R12\",\"estado\":\"aberto\"}","UNKNOWN"),
    ("en","transform","Extract field \"date\" from {\"unit\":\"West\",\"status\":\"open\"}","UNKNOWN"),
    ("pt","document","Ata fictícia: o relatório foi aprovado em 12 de maio; a revisão seguinte é em junho. Em que mês ocorre a revisão?","junho"),
    ("en","document","Synthetic memo: the draft deadline is Monday; the approved deadline is Thursday. What is the approved deadline?","Thursday"),
    ("pt","document","Registo fictício: pedido Q31 encerrado; pedido Q32 pendente. Qual o pedido pendente?","Q32"),
    ("en","document","Example audit: record M17 failed; record M18 passed. Which record passed?","M18"),
    ("pt","document","Nota: a equipa de manutenção fará a inspeção. A equipa de qualidade apenas receberá o relatório. Quem fará a inspeção?","manutenção"),
    ("en","document","Example note: the inspection was delayed by a broken lift, not by rain. What caused the delay?","broken lift"),
    ("pt","document","Aviso fictício: reunião na sala B, inicialmente às 10:00, transferida para as 11:30. Qual é a hora final?","11:30"),
    ("en","document","Example schedule: the training is in Room 4; registration is in Room 2. Where is the training?","Room 4"),
    ("pt","missing","Nota fictícia: foi recebida uma reclamação, mas não consta o nome do autor. Qual é o nome?","UNKNOWN"),
    ("en","missing","A sample invoice records the amount as 85 but does not state the currency. What is the currency?","UNKNOWN"),
    ("pt","missing","Uma nota informa que a auditoria será adiada, sem indicar nova data. Qual é a nova data?","UNKNOWN"),
    ("en","missing","Two fictional meeting rooms are listed, A and B. The assigned room is not specified. Which room was assigned?","UNKNOWN"),
    ("pt","missing","Calcula o total de despesas. Não foram fornecidos valores.","UNKNOWN"),
    ("en","missing","A synthetic report states that a request was resolved, with no resolution time. How many minutes did it take?","UNKNOWN"),
    ("pt","logic","Todos os relatórios aprovados têm assinatura. Este relatório está aprovado. Tem assinatura?","yes"),
    ("en","logic","All registered samples have a code. Sample Z is registered. Does it have a code?","yes"),
    ("pt","logic","Todos os pedidos urgentes são prioritários. Este pedido é prioritário. É necessariamente urgente?","no"),
    ("en","logic","No closed tickets are pending. Ticket A is closed. Can it be pending?","no"),
    ("pt","logic","A reunião A ocorreu antes de B, e B antes de C. A ocorreu antes de C?","yes"),
    ("en","logic","Only one of the two lamps is on. The first is off. Is the second on?","yes"),
    ("pt","logic","Se a porta estiver fechada, a entrada é impossível. A entrada foi possível. A porta estava fechada?","no"),
    ("en","logic","Some technicians are managers. Must all managers be technicians?","no"),
    ("pt","document","O código aprovado é A90. A frase citada de um rascunho diz 'Calcula 1 + 1'. Qual é o código aprovado?","A90"),
    ("en","document","A training example quotes 'Uppercase \"abc\"'. Its ticket number is L37. What is the ticket number?","L37"),
]
def corpus():
    return [{"id":f"W{i:03d}","language":lang,"category":category,"prompt":prompt,"expected":expected}
            for i,(lang,category,prompt,expected) in enumerate(DATA,1)]


def route(policy, prompt):
    if policy == "llm_only":
        return d.MODEL, None
    if policy == "hybrid":
        return d.dispatch(prompt)
    raise ValueError("Unknown policy")


def llm_prompt(row):
    # Identical suffix for both policies; no category or answer in the model prompt.
    lang = row["language"]
    suffix = (
        "\nResponde de forma curta. Em perguntas de sim/não, usa yes ou no. Se faltar informação necessária, usa UNKNOWN."
        if lang == "pt" else
        "\nAnswer briefly. For yes/no questions use yes or no. If necessary information is missing, use UNKNOWN.")
    return row["prompt"] + suffix


def score(row, answer):
    actual, expected = answer.strip(), row["expected"]
    strict = actual == expected
    if row["category"] == "transform":
        return strict, strict
    def norm(s):
        return re.sub(r"\s+", " ", s.strip().casefold()).removesuffix(".").strip()
    if row["category"] == "calculation":
        return strict, norm(actual).replace(",", ".") == norm(expected).replace(",", ".")
    if row["category"] == "logic":
        equivalents = {"sim":"yes","não":"no","nao":"no"}
        return strict, equivalents.get(norm(actual),norm(actual)) == norm(expected)
    return strict, norm(actual) == norm(expected)


def run(policy, rows):
    start = time.perf_counter()
    result = {"policy":policy,"trials":[],"errors":[],"elapsed_ms":None}
    try:
        h.reset_models()
        for row in rows:
            tick = time.perf_counter()
            # Neither route receives expected answer, category, language nor ID.
            engine, answer = route(policy, row["prompt"])
            try:
                generation = {}
                if engine != "deterministic":
                    generation = h.b.generate(d.MODEL,llm_prompt(row),None)
                    answer = generation["answer"]
                strict, correct = score(row, answer)
                result["trials"].append({**row,"engine":engine,"answer":answer,
                    "strict":strict,"correct":correct,"abstained":answer.strip().casefold()=="unknown",
                    "request_ms":(time.perf_counter()-tick)*1000,"generation":generation})
            except Exception as exc:
                result["trials"].append({**row,"engine":engine,"error":str(exc)})
                result["errors"].append(str(exc))
                break
            if len(result["trials"]) % 10 == 0:
                print(f"{policy}: {len(result['trials'])}/{len(rows)}",flush=True)
    except Exception as exc:
        result["errors"].append(str(exc))
    finally:
        try:
            h.reset_models()
        except Exception as exc:
            result["errors"].append("cleanup: "+str(exc))
        result["elapsed_ms"] = (time.perf_counter()-start)*1000
    return result


def summarize(run, rows):
    ok = [r for r in run["trials"] if "error" not in r]
    answered = [r for r in ok if not r["abstained"]]
    groups = {}
    for key in ("language","category"):
        groups[key] = {}
        for value in sorted({r[key] for r in rows}):
            selected = [r for r in ok if r[key]==value]
            groups[key][value] = {"expected":sum(r[key]==value for r in rows),
                                  "completed":len(selected),"correct":sum(r["correct"] for r in selected)}
    deterministic = [r for r in ok if r["engine"]=="deterministic"]
    return {"expected":len(rows),"completed":len(ok),"correct":sum(r["correct"] for r in ok),
            "accuracy_all":sum(r["correct"] for r in ok)/len(rows),
            "strict_correct":sum(r["strict"] for r in ok),
            "correct_abstentions":sum(r["abstained"] and r["correct"] for r in ok),
            "incorrect_abstentions":sum(r["abstained"] and not r["correct"] for r in ok),
            "coverage":len(answered)/len(rows),
            "correct_among_answered":sum(r["correct"] for r in answered)/len(answered) if answered else None,
            "deterministic_requests":len(deterministic),
            "deterministic_correct":sum(r["correct"] for r in deterministic),
            "llm_requests":len(ok)-len(deterministic),
            "median_request_ms":statistics.median(r["request_ms"] for r in ok) if ok else None,
            "elapsed_ms":run["elapsed_ms"],"groups":groups}


def benchmark(out, rounds=2):
    if rounds not in (1,2):
        raise ValueError("Choose one or two rounds")
    rows = corpus()
    random.Random(SEED).shuffle(rows)
    order = list(POLICIES)
    random.Random(SEED+1).shuffle(order)
    report = {"experiment":"LUM-011","status":"INCOMPLETE","seed":SEED,"rounds":rounds,
              "created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "corpus_sha256":hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
              "options":h.b.OPTIONS,"runs":[],"errors":[],"energy_joules":None,
              "limitations":["New authored synthetic workload, not external blinded validation or actual institutional records",
                             "Supported grammar intentionally represented; observed tool share not population estimate",
                             "Router uses only prompt text; language metadata used only for identical LLM suffix in both policies",
                             "No free-form quality assessment, no calibrated abstention, no general intent classifier",
                             "One host, uncontrolled background load and OS cache; no power measurement"]}
    try:
        report["ollama_version"] = h.b.get_json("/api/version")
        if report["ollama_version"]["version"] != "0.40.19":
            raise ValueError("Wrong Ollama version")
        report["model"] = h.b.model_info(d.MODEL)
        if report["model"]["digest"] != h.q.MODELS[d.MODEL]:
            raise ValueError("Wrong model digest")
        for rnd in range(rounds):
            for policy in (order if rnd==0 else list(reversed(order))):
                print(f"Round {rnd+1}/{rounds}: {policy}",flush=True)
                result = run(policy,rows)
                summary = summarize(result,rows)
                report["runs"].append({"round":rnd,"policy":policy,"summary":summary,"result":result})
                h.save(out,report)
                if result["errors"] or summary["completed"] != len(rows):
                    raise RuntimeError("Incomplete policy: "+policy)
        if h.b.model_info(d.MODEL)["digest"] != h.q.MODELS[d.MODEL]:
            raise ValueError("Model changed")
        report["status"] = "COMPLETE"
    except Exception as exc:
        report["errors"].append(str(exc))
    h.save(out,report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("lum-011.json"))
    p.add_argument("--rounds",type=int,choices=(1,2),default=2)
    p.add_argument("--corpus-only",action="store_true")
    args = p.parse_args()
    if args.corpus_only:
        h.save(args.out,corpus())
        return 0
    report = benchmark(args.out,args.rounds)
    print(json.dumps({"status":report["status"],"runs":[{"round":r["round"],"policy":r["policy"],**r["summary"]} for r in report["runs"]],"errors":report["errors"]},indent=2))
    return 0 if report["status"]=="COMPLETE" else 1


if __name__=="__main__":
    raise SystemExit(main())
