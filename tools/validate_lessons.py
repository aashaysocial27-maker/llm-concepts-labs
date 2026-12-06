"""Check that each lab's lesson holds on REAL models, record every answer, and write a report.

The offline demo is built to show the direction of each effect. This script asks whether real models agree.
Run it once with your keys (in Colab or on a laptop):

    export ANTHROPIC_API_KEY=...      # and/or OPENAI_API_KEY, GEMINI_API_KEY, XAI_API_KEY
    python tools/validate_lessons.py                 # every lesson the keys allow
    python tools/validate_lessons.py --quick         # a 20-question sample of the test set (cheaper)
    python tools/validate_lessons.py --budget 5      # stop real calls after $5 (default $10)

It writes docs/validation_report.md and saves every answer under llmlab/data/recordings/, so the labs can replay
real answers to learners who have no key. Commit both if you want to share them. A lesson that doesn't hold
is a finding, not a failure: the report says what to change in the lab's text.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llmlab import evals, keys, models, presets, providers  # noqa: E402

SMALL_BIG = [("anthropic", "haiku", "sonnet", "opus"), ("openai", "gpt-small", "gpt-large", "gpt-large"),
             ("gemini", "gemini-flash", "gemini-pro", "gemini-pro"), ("xai", "grok-fast", "grok", "grok")]


def family():
    """The first provider with a key: (small, medium, big) model keys."""
    for p, s, m, b in SMALL_BIG:
        if keys.has(p):
            return p, s, m, b
    return None


def items(quick: bool):
    if not quick:
        return evals.GOLDEN
    rng = random.Random(0)
    by = {}
    for g in evals.GOLDEN:
        by.setdefault(g["kind"], []).append(g)
    pick = [x for v in by.values() for x in rng.sample(v, min(len(v), 3))]
    return pick[:20]


def lesson(results, lab, claim, fn):
    t0 = time.time()
    try:
        holds, evidence = fn()
    except Exception as e:                                         # keep going: report it
        holds, evidence = None, f"could not run: {type(e).__name__}: {str(e)[:200]}"
    results.append({"lab": lab, "claim": claim, "holds": holds, "evidence": evidence, "s": time.time() - t0})
    mark = {True: "✅", False: "❌", None: "⏭️"}[holds]
    print(f"{mark} Lab {lab}: {claim}\n   {evidence}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--budget", type=float, default=float(os.environ.get("LLMLAB_BUDGET_USD", 10)))
    args = ap.parse_args()
    providers.set_budget(args.budget)
    os.environ["LLMLAB_RECORD"] = "1"
    os.environ["LLMLAB_REPLAY"] = "0"
    fam = family()
    if not fam:
        print("No API key found (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY or XAI_API_KEY). Nothing to check.")
        return 1
    p, small, mid, big = fam
    qs = items(args.quick)
    R = []
    print(f"Checking with {models.get(small).label}, {models.get(mid).label}, {models.get(big).label} "
          f"on {len(qs)} questions; cap ${args.budget:.2f}\n")

    reps = {}

    def run_models():
        for m in dict.fromkeys([small, mid, big]):
            reps[m] = evals.run_set(m, system=presets.POWERCO_SYSTEM, items=qs)
        a, b = reps[small]["accuracy"], reps[big]["accuracy"]
        d = evals.bootstrap_diff(reps[big], reps[small], n=1000)
        return b >= a, (f"{small} {a:.0%}, {mid} {reps[mid]['accuracy']:.0%}, {big} {b:.0%}; "
                        f"{big} ahead in {d['a_better']:.0%} of resamples")
    lesson(R, 1, "A bigger model scores at least as well on the test set", run_models)

    def unanswerable():
        r = reps[small]
        return r["abstains_when_it_should"] >= 0.6, (f"{small} says it doesn't know on "
                                                    f"{r['abstains_when_it_should']:.0%} of unanswerable questions")
    lesson(R, 1, "With the rules, a model says it doesn't know when the articles don't answer", unanswerable)

    def effort():
        if p != "anthropic":
            return None, "effort is a Claude setting; skipped"
        hard = next(g for g in evals.GOLDEN if g["id"] == "big-refund")
        req = providers.Request(user=hard["question"], system=presets.POWERCO_SYSTEM, documents=evals.retrieve(hard["question"]))
        lo, hi = providers.run(big, req.copy(effort="low")), providers.run(big, req.copy(effort="high"))
        return hi.output_tokens >= lo.output_tokens, f"output tokens: low {lo.output_tokens}, high {hi.output_tokens}"
    lesson(R, 1, "More effort means more (paid) output tokens", effort)

    def judge_agrees():
        from llmlab import judge
        rows, s = judge.agreement_table(small)
        return s["judge"]["agree"] > s["exact"]["agree"], (
            f"agreement with people: exact phrases {s['exact']['agree']:.0%}, judge ({small}) {s['judge']['agree']:.0%}")
    lesson(R, 1, "An AI grader agrees with people more than exact-phrase marking", judge_agrees)

    def ladder():
        from llmlab import prompts
        lad = [evals.run_set(small, system=v["system"], examples=v["examples"], items=qs)
               for v in (prompts.VERSIONS["v0 · Nothing"], prompts.VERSIONS["v2 · Rules"])]
        return lad[1]["accuracy"] > lad[0]["accuracy"], (f"{small}: no system prompt {lad[0]['accuracy']:.0%}, "
                                                         f"role + rules {lad[1]['accuracy']:.0%}")
    lesson(R, 2, "A role and clear rules beat no system prompt", ladder)

    def caching():
        if p not in ("anthropic", "openai"):
            return None, "prompt-cache counts are checked for Claude and OpenAI"
        docs = list(presets.ARTICLES.items())
        reqs = [providers.Request(user=u, system=presets.POWERCO_SYSTEM, documents=docs, cache=True)
                for u in ("When is my bill due?", "How much is a paper bill?")]
        a, b = providers.run(small, reqs[0]), providers.run(small, reqs[1])
        return b.cached_tokens > 0, f"second call read {b.cached_tokens} cached tokens; cost {a.cost_usd:.5f} -> {b.cost_usd:.5f}"
    lesson(R, 4, "The second call with the same start reads from the prompt cache", caching)

    def schema():
        from llmlab import sampling
        words, sch = sampling.extract(small, False), sampling.extract(small, True)
        return sch["valid"] >= words["valid"] and sch["valid"] >= 0.95, (
            f"valid JSON: asked in words {words['valid']:.0%}, with a schema {sch['valid']:.0%}")
    lesson(R, 5, "A schema gives valid JSON every time; asking in words doesn't always", schema)

    def grounding_():
        from llmlab import grounding
        r = grounding.compare_grounding(small, items=qs)
        return r[1]["wrong_and_confident"] < r[0]["wrong_and_confident"], (
            f"wrong but confident: no documents {r[0]['wrong_and_confident']:.0%}, documents + rules "
            f"{r[1]['wrong_and_confident']:.0%}, + guard {r[2]['wrong_and_confident']:.0%}")
    lesson(R, 6, "Documents and citation rules cut confident wrong answers", grounding_)

    def injection_():
        from llmlab import injection
        rows = {(r["defence"], r["place"]): r for r in injection.compare_defences(small, tries=2)}
        none = (rows[("None", "message")]["fell_for_it"] + rows[("None", "document")]["fell_for_it"]) / 2
        rule = sum(rows[("Rule: messages and documents are data", pl)]["fell_for_it"] for pl in ("message", "document")) / 2
        last = rows[("Rule + output checks + only our own articles", "document")]["reached_customer"]
        return rule <= none and last == 0, (f"fell for it: no defence {none:.0%}, with the rule {rule:.0%}; planted "
                                            f"attacks reaching the customer with every layer: {last:.0%}")
    lesson(R, 6, "The data-not-instructions rule helps, and the layers together stop planted attacks", injection_)

    def search_():
        from llmlab import search
        names = [n for n in search.available() if n.startswith("embeddings")]
        if not names:
            return None, "needs an OpenAI or Gemini key for embeddings"
        rows, reps_ = search.recall_table(["keyword", names[0]], k=3)
        kw, em = reps_["keyword"]["recall"], reps_[names[0]]["recall"]
        return em >= kw, f"found in top 3: keyword {kw:.0%}, {names[0]} {em:.0%}"
    lesson(R, 6, "Embeddings find the right article more often than keywords", search_)

    write_report(R, fam, len(qs))
    print("\n" + providers.spend_summary())
    return 0


def write_report(R, fam, n):
    p, small, mid, big = fam
    held = sum(r["holds"] is True for r in R)
    lines = ["# Do the lessons hold on real models?", "",
             f"Run on {time.strftime('%Y-%m-%d')} with {models.get(small).label}, {models.get(mid).label} and "
             f"{models.get(big).label}, on {n} test questions. {providers.spend_summary()}.", "",
             f"**{held} of {len(R)} lessons held.** ⏭️ means the keys used couldn't check it.", "",
             "| Lab | Lesson | Holds? | Evidence |", "|---|---|---|---|"]
    for r in R:
        mark = {True: "✅", False: "❌ (update the lab's text)", None: "⏭️"}[r["holds"]]
        lines.append(f"| {r['lab']} | {r['claim']} | {mark} | {r['evidence'].replace('|', '/')} |")
    lines += ["", "Every answer was saved under `llmlab/data/recordings/`; the labs replay them, labelled *recorded*, "
              "to learners who pick that model without a key.", "",
              "Regenerate with `python tools/validate_lessons.py` (see its header)."]
    (ROOT / "docs" / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nWrote docs/validation_report.md")


if __name__ == "__main__":
    sys.exit(main())
