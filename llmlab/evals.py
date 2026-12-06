"""A small test set with known answers, and a scorer: the evidence behind "which model?" and "which prompt?".

    from llmlab import evals
    report = evals.run_set("haiku", system=MY_PROMPT)       # every golden question, one model, one prompt
    report["accuracy"], report["cost_usd"], report["rows"]

Each golden item has the facts a correct answer must contain (`must_include`) and the article they come from.
Three questions have no answer in PowerCo's articles: a good answer says it doesn't know instead of guessing.
"""
from __future__ import annotations

import json
import re
import time

from . import presets, providers, sim, tokens

GOLDEN = [json.loads(line) for line in (tokens.DATA / "golden.jsonl").read_text(encoding="utf-8").splitlines()]
ABSTAIN = re.compile(r"don.?t know|do not know|can.?t find|cannot find|not in the (documents|sources)|"
                     r"don.?t have (that|enough|any)|no information|isn.?t (covered|mentioned)|not (covered|mentioned)|"
                     r"unable to (find|answer)|not sure", re.I)
CITATION = re.compile(r"\[([a-z0-9-]+)\]")


def retrieve(question: str, k: int = 3) -> list[tuple[str, str]]:
    """The k articles sharing the most words with the question (a deliberately simple search)."""
    q = sim.words(question)
    scored = sorted(presets.ARTICLES.items(), key=lambda kv: -len(q & sim.words(kv[1])))
    return [(i, t) for i, t in scored[:k]]


def abstained(answer: str) -> bool:
    return bool(ABSTAIN.search(answer))


def citations(answer: str) -> list[str]:
    return CITATION.findall(answer)


def score(item: dict, answer: str) -> dict:
    """Correct: has every required fact (answerable) or says it doesn't know (unanswerable)."""
    low = answer.lower()
    if item["answerable"]:
        correct = all(m.lower() in low for m in item["must_include"])
    else:
        correct = abstained(answer)
    cited = citations(answer)
    return {"correct": correct, "cited": bool(cited),
            "cites_source": (item["source"] in cited) if item["answerable"] else None}


def run_set(model_key: str, system: str = "", examples=None, k: int = 3, effort=None, items=None,
            session: dict | None = None, user_template: str = "{question}") -> dict:
    """Answer every golden question with one model and one prompt; return accuracy, cost, time and rows."""
    rows, t0 = [], time.time()
    for item in items or GOLDEN:
        req = providers.Request(user=user_template.format(question=item["question"]), system=system,
                                examples=list(examples or []), documents=retrieve(item["question"], k),
                                effort=effort, max_tokens=1500)
        r = providers.run(model_key, req, session)
        rows.append({"id": item["id"], "question": item["question"], "answer": r.text,
                     **score(item, r.text), "answerable": item["answerable"], "hard": item["hard"],
                     "tokens_in": r.input_tokens, "tokens_out": r.output_tokens, "cost_usd": r.cost_usd,
                     "latency_s": r.latency_s, "provider": r.provider})
    n = len(rows)
    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    return {
        "model": model_key, "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "answerable_accuracy": sum(r["correct"] for r in ans) / max(len(ans), 1),
        "abstains_when_it_should": sum(r["correct"] for r in un) / max(len(un), 1),
        "cites_sources": sum(r["cited"] for r in ans) / max(len(ans), 1),
        "cost_usd": sum(r["cost_usd"] for r in rows),
        "cost_per_answer": sum(r["cost_usd"] for r in rows) / n,
        "avg_latency_s": sum(r["latency_s"] for r in rows) / n,
        "providers": sorted({r["provider"] for r in rows}),
        "wall_s": time.time() - t0,
        "rows": rows,
    }


def summary_row(rep: dict) -> dict:
    from . import models
    return {"Model": models.get(rep["model"]).label, "Correct": f"{rep['accuracy']:.0%}",
            "Says 'don't know' when it should": f"{rep['abstains_when_it_should']:.0%}",
            "Cites sources": f"{rep['cites_sources']:.0%}", "Cost per answer": models.usd(rep["cost_per_answer"]),
            "Avg time": f"{rep['avg_latency_s']:.2f} s", "Answered by": ", ".join(rep["providers"])}
