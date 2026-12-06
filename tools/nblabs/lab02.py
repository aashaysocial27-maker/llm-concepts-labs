"""Lab 2 · Build the prompt: system prompts (7), prompt engineering (6), few-shot examples (8), chain of thought (18)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md

NAME = "02_build_the_prompt"

CELLS = [
    md(f"""
# Lab 2 · Build the prompt

{colab_badge(NAME)}

**Time:** about 75 minutes · **Level:** beginner · **Runs:** free with the offline demo; real answers with any key

In Lab 1 you picked a model by testing it. Now you change what you **tell** it. You build PowerCo's prompt one
change at a time (a role, clear rules, examples, steps) and measure each change on the same 69 test questions.
A prompt is a product decision written in plain language; this lab treats it like one: versioned, tested,
and checked for what each change breaks.
"""),
    concept_header(2),
    md("""
| Part | You do | Concept | Time |
|---|---|---|---|
| A | Write a system prompt from a role and rules | 7 System prompts | 15 min |
| B | Measure each prompt change on the test set; find regressions | 6 Prompt engineering | 20 min |
| C | Teach a format with examples; choose examples per message | 8 Few-shot examples | 20 min |
| D | Ask for steps before the answer | 18 Chain of thought | 10 min |
| E | The same in the playground | all four | 10 min |

Exercises are marked **✏️**. Each has a check: ✅ means done; ❌ gives a hint and uses a reference answer so
**Run all** always works. Solutions: `notebooks/solutions/`.
"""),
    md("## Setup"),
    code(SETUP),
    code('''import pandas as pd
from llmlab import models, keys, providers, evals, presets, prompts, checks

MODEL = "haiku"          # try "gpt-small", "gemini-flash" or "grok-fast" too: you'll be asked for a key
keys.need(MODEL)'''),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · Standing instructions

{concept_tag(7)}

A **system prompt** is sent with every message: who the assistant is, how it writes, what it may and may not
do. The customer never sees it. Same question, three system prompts:
"""),
    code('''question = "How long does a refund over $500 take?"
docs = evals.retrieve(question)
for name in ["v0 · Nothing", "v1 · Role", "v2 · Rules"]:
    r = providers.run(MODEL, providers.Request(user=question, system=prompts.VERSIONS[name]["system"], documents=docs))
    print(f"--- {name} ({r.output_tokens} tokens out, answered by {r.provider})\\n{r.text}\\n")'''),
    md("""
A good system prompt has a **role**, **rules** a colleague could check (length, tone, sources, citations), and
a **fallback**: what to do when the answer isn't there. Write them as short separate lines, so you can change
one and test it.

**✏️ Exercise 1.** Write `build_system_prompt(role, rules, fallback=None)`: the role on the first line, then
each rule on its own line as `- rule`, then the fallback as one more `- ` line if given.
"""),
    code('''def build_system_prompt(role, rules, fallback=None):
    lines = [role.strip()] + [f"- {r.strip()}" for r in rules if r.strip()]
    if fallback:
        lines.append(f"- {fallback.strip()}")
    return "\\n".join(lines)''',
         '''def build_system_prompt(role, rules, fallback=None):
    # TODO: role, then "- rule" for each rule, then "- fallback" if there is one; join with newlines
    raise NotImplementedError'''),
    code('''build_system_prompt = checks.check_build_system_prompt(build_system_prompt)
mine = build_system_prompt(prompts.ROLE, prompts.RULES[:2], prompts.RULES[2])
print(mine)'''),
    md("""
> **Takeaway (7):** the system prompt is the assistant's job description. Keep it short, specific and
> checkable, and keep it in version control like code.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · One change at a time, measured

{concept_tag(6)}

**Prompt engineering** is mostly being clear: say the task, give the context, state the rules, show the format.
The only way to know a change helped is to test it. Here are five versions; each changes one thing:
"""),
    code('''pd.DataFrame([{"Version": k, "What changed": v["changed"], "System prompt": v["system"][:90] + "...",
               "Examples": len(v["examples"])} for k, v in prompts.VERSIONS.items()])'''),
    code('''ladder = prompts.ladder(MODEL)
pd.DataFrame([{"Version": r["version"], "Correct": f"{r['accuracy']:.0%}",
               "Says 'don't know' when it should": f"{r['abstains_when_it_should']:.0%}",
               "Cites sources": f"{r['cites_sources']:.0%}", "Cost per answer": models.usd(r["cost_per_answer"]),
               "Answered by": ", ".join(r["providers"])} for r in ladder])'''),
    md("""
Read it row by row. The **rules** (v2) teach citing sources and saying "I don't know"; the **steps** (v4)
help on the hard questions. Not every change moves accuracy: examples (v3) change the *style* (Part C).

A change can also **break** something that worked. Before shipping a new prompt, list what got worse.

**✏️ Exercise 2.** Write `regressions(before, after)`: the IDs of questions correct in `before` and wrong in
`after` (both are reports from `evals.run_set`; each has `rows` with `id` and `correct`).
"""),
    code('''def regressions(before, after):
    was = {r["id"]: r["correct"] for r in before["rows"]}
    return [r["id"] for r in after["rows"] if was.get(r["id"]) and not r["correct"]]''',
         '''def regressions(before, after):
    # TODO: IDs where before was correct and after is not
    raise NotImplementedError'''),
    code('''regressions = checks.check_regressions(regressions)
for a, b in zip(ladder, ladder[1:]):
    fixed = [x["id"] for x in b["rows"] if x["correct"] and not next(y for y in a["rows"] if y["id"] == x["id"])["correct"]]
    print(f"{a['version']:14} -> {b['version']:14} fixed {fixed or '-'}  broke {regressions(a, b) or '-'}")'''),
    md("""
Look at what v2 *broke*. The rule "if the documents don't say, say you don't know" fixed the unanswerable
questions, and made the model refuse some it *could* answer: a customer who writes *afford* instead of
*struggling to pay*, or asks in Hinglish. The score still went up, so without this list you would never see
it. Fix it with another change (an example of a paraphrased question, a rule to answer in the customer's
language), and test again.

The test marks answers by exact phrases. A prompt that makes the model say *"ten working days"* would look like
a regression when it isn't. Before you reject a prompt change, re-mark with the AI grader from Lab 1:
`evals.run_set(MODEL, system=..., scorer=judge.scorer("haiku"))`.

### Break it: drop the rules you think are obvious

Remove the last two rules (sources and the fallback) and test again:
"""),
    code('''short = build_system_prompt(prompts.ROLE, prompts.RULES[:1])
broken = evals.run_set(MODEL, system=short)
full = ladder[2]
print(f"All rules:     {full['accuracy']:.0%} correct, says 'don't know' {full['abstains_when_it_should']:.0%}, cites {full['cites_sources']:.0%}")
print(f"First rule only: {broken['accuracy']:.0%} correct, says 'don't know' {broken['abstains_when_it_should']:.0%}, cites {broken['cites_sources']:.0%}")
print("Broke:", regressions(full, broken))'''),
    md("""
Without the fallback, the model answers questions it has no source for (Lab 6 calls this a *hallucination*).
Rules that seem obvious to you are not obvious to a model.

> **Takeaway (6):** clear task + context + rules + format. Change one thing, test, and check what broke.
"""),
    # ---------------------------------------------------------------- C
    md(f"""
## Part C · Show, don't tell

{concept_tag(8)}

**Few-shot examples** are worked question-and-answer pairs in the prompt. The model copies their pattern:
format, length, tone, labels. It's often easier to show a house style than to describe it.
"""),
    code('''for name in ["v2 · Rules", "v3 · Examples"]:
    v = prompts.VERSIONS[name]
    r = providers.run(MODEL, providers.Request(user=presets.ASHA, system=v["system"], examples=v["examples"],
                                               documents=[("duplicate-payments", presets.ARTICLES["duplicate-payments"])]))
    print(f"--- {name}\\n{r.text}\\n")'''),
    md("""
Examples also turn a model into a **classifier**: show messages with their labels, and it answers with a label.
PowerCo has 30 labelled tickets; 15 of them belong to the five labels used here. Which examples should go in the prompt? Fixed ones work for messages that look
like them. **Dynamic few-shot** picks, for each message, the examples most like it.

**✏️ Exercise 3.** Write `pick_examples(message, bank, k)`: the `k` pairs from `bank` (a list of
`(text, label)`) whose text shares the most words with the message. Use `sim.words(text)` (a set of
lower-cased word stems). On ties keep the bank's order.
"""),
    code('''from llmlab import sim

def pick_examples(message, bank, k=2):
    q = sim.words(message)
    ranked = sorted(enumerate(bank), key=lambda ie: (-len(q & sim.words(ie[1][0])), ie[0]))
    return [ex for _, ex in ranked[:k]]''',
         '''from llmlab import sim

def pick_examples(message, bank, k=2):
    q = sim.words(message)
    # TODO: sort the bank by overlap len(q & sim.words(text)), largest first (sorted() keeps ties in order)
    raise NotImplementedError'''),
    code('''pick_examples = checks.check_pick_examples(pick_examples)
import json
labels = {"outage", "billing", "meter", "moving", "other"}            # this classifier's five labels
tickets = [t for t in (json.loads(l) for l in open("llmlab/data/tickets.jsonl", encoding="utf-8"))
           if t["label"]["intent"] in labels]
instruction = "Classify the message as outage, billing, meter, moving or other. Answer with the label only."

def accuracy(choose_examples):
    right = 0
    for t in tickets:
        r = providers.run(MODEL, providers.Request(user=t["text"], system=instruction, examples=choose_examples(t["text"])))
        right += r.text.strip().lower().rstrip(".") == t["label"]["intent"]
    return right / len(tickets)

for label, chooser in [("No examples", lambda m: []),
                       ("3 fixed examples", lambda m: prompts.EXAMPLE_BANK[:3]),
                       ("3 picked per message", lambda m: pick_examples(m, prompts.EXAMPLE_BANK, 3))]:
    print(f"{label:24} {accuracy(chooser):.0%} of {len(tickets)} tickets labelled correctly")'''),
    md("""
Examples cost tokens on every request (Lab 3), and the model copies *everything* about them, including
mistakes and quirks. Use a few good, varied ones.

> **Takeaway (8):** two or three examples teach a format faster than paragraphs of rules. Choose them to match
> the message, and keep them correct.
"""),
    # ---------------------------------------------------------------- D
    md(f"""
## Part D · Steps before the answer

{concept_tag(18)}

**Chain of thought:** ask the model to work through the steps before answering. It helps on questions with
several facts or a calculation, and costs more output tokens. Reasoning models (Lab 1, concept 19) do this
on their own, in hidden thinking.
"""),
    code('''multi = ("I paid ₹1,200 twice on 2 Dec and once more on 3 Dec by mistake. It's now 6 Dec. "
         "When should I expect all the duplicates back?")
for name in ["v3 · Examples", "v4 · Steps"]:
    v = prompts.VERSIONS[name]
    r = providers.run(MODEL, providers.Request(user=multi, system=v["system"],
                                               documents=[("duplicate-payments", presets.ARTICLES["duplicate-payments"])]))
    print(f"--- {name}: {r.output_tokens} output tokens, {models.usd(r.cost_usd)}\\n{r.text}\\n")'''),
    code('''hard = [r for r in ladder[-1]["rows"] if r["hard"]]
before = [r for r in ladder[-2]["rows"] if r["hard"]]
print(f"Hard questions right without steps: {sum(r['correct'] for r in before)}/{len(before)}, "
      f"with steps: {sum(r['correct'] for r in hard)}/{len(hard)}")
print(f"Cost per answer: {models.usd(ladder[-2]['cost_per_answer'])} -> {models.usd(ladder[-1]['cost_per_answer'])}")'''),
    md("""
The steps show up in the answer. For customers, ask the model to put its working in a separate part you strip
before sending, or use a reasoning model and keep the thinking hidden.

> **Takeaway (18):** steps first helps on multi-step questions, at the price of more output tokens. Test whether
> your questions need it.

### Compare with Lab 1

In Lab 1, the offline demo needed Sonnet with the v2 prompt to pass 75%. Here, Haiku with v4 gets there for a
fraction of the price. **A better prompt can be cheaper than a bigger model.** Check it with real models: run
the next cell with keys.
"""),
    code('''for m, v in [("haiku", "v4 · Steps"), ("sonnet", "v2 · Rules")]:
    rep = evals.run_set(m, system=prompts.VERSIONS[v]["system"], examples=prompts.VERSIONS[v]["examples"])
    print(f"{models.get(m).label:40} {v:14} {rep['accuracy']:.0%} correct, {models.usd(rep['cost_per_answer'])} per answer "
          f"({', '.join(rep['providers'])})")'''),
    # ---------------------------------------------------------------- E
    md("""
## Part E · In the playground

- **🆚 Compare A/B**: presets *System prompt*, *Few-shot* and *Chain of thought* put two prompts side by side on
  one message. Edit either side and run again; save your best as an experiment.
- **🏁 Test set** → *Prompt versions*: every version on the 69 questions, with the first one that passes your mark.
  Choose *Your own* to test a prompt you wrote.

`docs/guides/lab02_for_managers.md` is a 15-minute guide for colleagues who don't code.
"""),
    md("## Quick check\n\nThree questions on this lab. Type your letters in the second cell; answers are explained there."),
    code('''from llmlab import quiz
quiz.show(2)'''),
    code('''quiz.check(2, quiz.answers(2))''',
         '''quiz.check(2, "")      # your answers, e.g. "b a c"'''),
    code('''from llmlab import providers
print(providers.spend_summary())      # what this notebook has cost so far'''),
    code('''from llmlab.playground import launch
app = launch()
# app.close()'''),
    md("""
## Reflect

1. Who in your team should own the system prompt, and how would they know a change is safe to ship?
2. Your examples all come from English-speaking customers. What might go wrong for others?
3. Steps first raised accuracy and cost. For which PowerCo jobs is that worth it?

**Next:** Lab 3 counts and prices what you just built: tokens, context windows, and cost per month.
"""),
]
