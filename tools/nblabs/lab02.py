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
# What: Load pandas, the tool that shows results as tables. Why: comparing prompt versions is a side-by-side job, and a table makes it quick.
# Load the course helpers: model cards, keys, the code that calls models, the test set, preset text, prompt versions
from llmlab import models, keys, providers, evals, presets, prompts, checks
# What: and checks. Why: they handle the plumbing, so your time goes on writing and testing the prompt.

MODEL = "haiku"          # try "gpt-small", "gemini-flash" or "grok-fast" too: you'll be asked for a key
# What: Choose the model that answers in this lab. Why: we keep the model fixed, so any change in results comes from the prompt alone.
keys.need(MODEL)
# What: Make sure there's a key for it (asked as hidden input), or the offline demo stands in. Why: the key is how the provider bills you; it never appears in the notebook.'''),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · Standing instructions

{concept_tag(7)}

A **system prompt** is sent with every message: who the assistant is, how it writes, what it may and may not
do. The customer never sees it. Same question, three system prompts:
"""),
    code('''question = "How long does a refund over $500 take?"
# What: Pick a test question about large refunds. Why: it has a real answer in PowerCo's articles, so you can see which prompt gets it right.
docs = evals.retrieve(question)
# What: Find the help articles most relevant to the question. Why: every version gets the same facts, so only the instructions differ.
for name in ["v0 · Nothing", "v1 · Role", "v2 · Rules"]:
    # What: Try three system prompts in turn: none, a role, and a role with rules. Why: see what each layer of instruction changes before you measure it properly.
    r = providers.run(MODEL, providers.Request(user=question, system=prompts.VERSIONS[name]["system"], documents=docs))
    # What: Ask the question with this version of the system prompt. Why: same question, same articles, so any difference comes from the instructions.
    print(f"--- {name} ({r.output_tokens} tokens out, answered by {r.provider})\\n{r.text}\\n")
    # What: Print the version, its length in output tokens, who answered, and the answer. Why: longer answers cost more on every reply; compare quality and length together.'''),
    md("""
A good system prompt has a **role**, **rules** a colleague could check (length, tone, sources, citations), and
a **fallback**: what to do when the answer isn't there. Write them as short separate lines, so you can change
one and test it.

**✏️ Exercise 1.** Write `build_system_prompt(role, rules, fallback=None)`: the role on the first line, then
each rule on its own line as `- rule`, then the fallback as one more `- ` line if given.
"""),
    code('''def build_system_prompt(role, rules, fallback=None):
    # What: Define a builder that turns a role, a list of rules and a fallback into one system prompt. Why: rules kept as separate lines can each be changed and tested on their own, like settings.
    lines = [role.strip()] + [f"- {r.strip()}" for r in rules if r.strip()]
    # What: Start with the role, then add each non-empty rule as a "- " line. Why: short separate rules are easy for the model to follow and easy for a colleague to check.
    if fallback:
        # What: If there's a fallback (what to do when the answer isn't there), add it last. Why: without one, the model makes up answers it has no source for, and customers act on them.
        lines.append(f"- {fallback.strip()}")
    return "\\n".join(lines)
    # What: Join the lines into one block of text. Why: the system prompt is sent as one piece of text with every message.''',
         '''def build_system_prompt(role, rules, fallback=None):
    # What: Define a builder that turns a role, a list of rules and a fallback into one system prompt. Why: rules kept as separate lines can each be changed and tested on their own, like settings.
    # TODO: role, then "- rule" for each rule, then "- fallback" if there is one; join with newlines
    #   Why: a clear, checkable prompt is the assistant's job description; it decides what every customer is told.
    raise NotImplementedError'''),
    code('''build_system_prompt = checks.check_build_system_prompt(build_system_prompt)
# What: Wrap your function in the course's checker, which tests it on known cases. Why: prove the builder works before every later result depends on it.
mine = build_system_prompt(prompts.ROLE, prompts.RULES[:2], prompts.RULES[2])
# What: Build a prompt from PowerCo's role, its first two rules and the third as the fallback. Why: this is the kind of prompt a team would write, review and keep in version control.
print(mine)   # What: Print it. Why: read it as the model will: is every rule clear and checkable?'''),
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
               "Examples": len(v["examples"])} for k, v in prompts.VERSIONS.items()])
# What: Show the five prompt versions: what changed in each, the start of the system prompt, and how many examples it has. Why: every change gets a name and a reason, like a change log, so results can be traced to it.'''),
    code('''ladder = prompts.ladder(MODEL)
# What: Run the whole test set once per prompt version (the "ladder"). Why: the only way to know a prompt change helped is to measure it on the same questions.
# Show a table per version: correct, says "don't know" when it should, cites sources, cost per answer, and who
pd.DataFrame([{"Version": r["version"], "Correct": f"{r['accuracy']:.0%}",
               "Says 'don't know' when it should": f"{r['abstains_when_it_should']:.0%}",
               "Cites sources": f"{r['cites_sources']:.0%}", "Cost per answer": models.usd(r["cost_per_answer"]),
               "Answered by": ", ".join(r["providers"])} for r in ladder])
# What: answered. Why: a change can raise one number and lower another; the business needs all of them before shipping.'''),
    md("""
Read it row by row. The **rules** (v2) teach citing sources and saying "I don't know"; the **steps** (v4)
help on the hard questions. Not every change moves accuracy: examples (v3) change the *style* (Part C).

A change can also **break** something that worked. Before shipping a new prompt, list what got worse.

**✏️ Exercise 2.** Write `regressions(before, after)`: the IDs of questions correct in `before` and wrong in
`after` (both are reports from `evals.run_set`; each has `rows` with `id` and `correct`).
"""),
    code('''def regressions(before, after):
    # What: Define a function that finds regressions: questions a change broke. Why: an overall score can go up while some customers start getting wrong answers; this finds them.
    was = {r["id"]: r["correct"] for r in before["rows"]}
    # What: Note which questions were right before the change. Why: those are the ones that must stay right.
    return [r["id"] for r in after["rows"] if was.get(r["id"]) and not r["correct"]]
    # What: Return the questions that were right before and are wrong after. Why: each one is a customer who gets a worse answer after your "improvement".''',
         '''def regressions(before, after):
    # What: Define a function that finds regressions: questions a change broke. Why: an overall score can go up while some customers start getting wrong answers; this finds them.
    # TODO: IDs where before was correct and after is not
    #   Why: a change that fixes five questions and breaks two needs a closer look before it ships.
    raise NotImplementedError'''),
    code('''regressions = checks.check_regressions(regressions)
# What: Wrap your function in the checker. Why: a regression finder that misses regressions gives false confidence.
for a, b in zip(ladder, ladder[1:]):
    # What: Walk up the ladder, comparing each version with the next. Why: each step is one change, so each fix or break can be pinned on it.
    fixed = [x["id"] for x in b["rows"] if x["correct"] and not next(y for y in a["rows"] if y["id"] == x["id"])["correct"]]
    # What: List the questions this change fixed. Why: the gains of the change.
    print(f"{a['version']:14} -> {b['version']:14} fixed {fixed or '-'}  broke {regressions(a, b) or '-'}")
    # What: Print what each step fixed and what it broke. Why: you ship a change when what it fixes is worth more than what it breaks.'''),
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
# What: Build a prompt with only the first rule, leaving out the rest and the fallback. Why: see what happens when rules that seem obvious are missing.
broken = evals.run_set(MODEL, system=short)
# What: Run the test set with that short prompt. Why: measure the damage instead of guessing.
full = ladder[2]
# What: Take the full version with all the rules (v2) to compare against. Why: the baseline that already works.
print(f"All rules:     {full['accuracy']:.0%} correct, says 'don't know' {full['abstains_when_it_should']:.0%}, cites {full['cites_sources']:.0%}")
# What: Print the full prompt's results. Why: correct, says "don't know" and cites sources are the three things a support answer needs.
print(f"First rule only: {broken['accuracy']:.0%} correct, says 'don't know' {broken['abstains_when_it_should']:.0%}, cites {broken['cites_sources']:.0%}")
# What: Print the short prompt's results. Why: compare: missing rules show up as made-up answers and missing citations.
print("Broke:", regressions(full, broken))
# What: Print which questions the short prompt broke. Why: these are the customers who would get worse answers if a rule were dropped by accident.'''),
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
    # What: Try the version with rules, then the one that adds examples. Why: see how examples change the style of the answer.
    v = prompts.VERSIONS[name]
    # What: Get that version's system prompt and examples. Why: examples travel with the prompt and are sent on every request.
    r = providers.run(MODEL, providers.Request(user=presets.ASHA, system=v["system"], examples=v["examples"],
                                               documents=[("duplicate-payments", presets.ARTICLES["duplicate-payments"])]))
    # What: Ask Asha's question about her double payment with that version, with the duplicate-payments article. Why: a real customer message shows the house style the examples teach.
    print(f"--- {name}\\n{r.text}\\n")   # What: Print the answer. Why: compare format, length and tone between the two.'''),
    md("""
Examples also turn a model into a **classifier**: show messages with their labels, and it answers with a label.
PowerCo has 30 labelled tickets; 15 of them belong to the five labels used here. Which examples should go in the prompt? Fixed ones work for messages that look
like them. **Dynamic few-shot** picks, for each message, the examples most like it.

**✏️ Exercise 3.** Write `pick_examples(message, bank, k)`: the `k` pairs from `bank` (a list of
`(text, label)`) whose text shares the most words with the message. Use `sim.words(text)` (a set of
lower-cased word stems). On ties keep the bank's order.
"""),
    code('''from llmlab import sim
# What: Load the course's simple word-matching helper. Why: it finds which examples share words with a message, without any extra cost.

def pick_examples(message, bank, k=2):
    # What: Define a function that picks the k examples most similar to a message. Why: examples close to the customer's message teach the model more than fixed ones.
    q = sim.words(message)
    # What: Get the set of words in the message. Why: shared words are a cheap way to judge which examples are similar.
    # Sort the examples by how many words they share with the message, most first, keeping ties in their original
    ranked = sorted(enumerate(bank), key=lambda ie: (-len(q & sim.words(ie[1][0])), ie[0]))
    # What: order. Why: the best-matching examples go in; the order must be stable so results can be repeated.
    return [ex for _, ex in ranked[:k]]
    # What: Return the top k. Why: a few good examples are enough; each extra one costs tokens on every request.''',
         '''from llmlab import sim
# What: Load the course's simple word-matching helper. Why: it finds which examples share words with a message, without any extra cost.

def pick_examples(message, bank, k=2):
    # What: Define a function that picks the k examples most similar to a message. Why: examples close to the customer's message teach the model more than fixed ones.
    q = sim.words(message)
    # What: Get the set of words in the message. Why: shared words are a cheap way to judge which examples are similar.
    # TODO: sort the bank by overlap len(q & sim.words(text)), largest first (sorted() keeps ties in order)
    #   Why: the closest examples teach the most, and fewer examples keep the cost per request down.
    raise NotImplementedError'''),
    code('''pick_examples = checks.check_pick_examples(pick_examples)
# What: Wrap your function in the checker. Why: confirm it picks the right examples before measuring with it.
import json
# What: Load the tool that reads JSON records. Why: the labelled tickets are stored one JSON record per line.
labels = {"outage", "billing", "meter", "moving", "other"}            # this classifier's five labels
# What: The five labels this classifier uses. Why: sorting tickets into a few queues sends each to the right team faster.
tickets = [t for t in (json.loads(l) for l in open("llmlab/data/tickets.jsonl", encoding="utf-8"))
           if t["label"]["intent"] in labels]
# What: Load PowerCo's labelled tickets, keeping those with one of the five labels. Why: tickets with known labels let us measure accuracy instead of guessing.
instruction = "Classify the message as outage, billing, meter, moving or other. Answer with the label only."
# What: The instruction for the classifier: answer with the label only. Why: a single label is easy for software to route; extra words would break that.

def accuracy(choose_examples):
    # What: Define how to measure accuracy for a given way of choosing examples. Why: the same measurement for every approach keeps the comparison fair.
    right = 0   # What: Start counting right answers at zero. Why: we count one by one, then divide by the total.
    for t in tickets:   # What: Go through every labelled ticket. Why: each ticket is one test case.
        r = providers.run(MODEL, providers.Request(user=t["text"], system=instruction, examples=choose_examples(t["text"])))
        # What: Ask the model to label it, with the examples chosen for this ticket. Why: this is what would happen for each real incoming ticket.
        right += r.text.strip().lower().rstrip(".") == t["label"]["intent"]
        # What: Count it as right if the answer (lower case, without a final full stop) is the true label. Why: small formatting differences shouldn't count as wrong.
    return right / len(tickets)
    # What: Return the share labelled correctly. Why: a share is easy to compare between approaches.

for label, chooser in [("No examples", lambda m: []),
                       ("3 fixed examples", lambda m: prompts.EXAMPLE_BANK[:3]),
                       ("3 picked per message", lambda m: pick_examples(m, prompts.EXAMPLE_BANK, 3))]:
    # What: Try three approaches: no examples, three fixed examples, and three picked for each message. Why: find whether choosing examples per message is worth the extra effort.
    print(f"{label:24} {accuracy(chooser):.0%} of {len(tickets)} tickets labelled correctly")
    # What: Print the accuracy for each approach. Why: a mislabelled ticket goes to the wrong team and waits longer; accuracy here is customer waiting time.'''),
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
# What: A question with several steps: three payments over two days, asked a few days later. Why: steps-first prompting is meant to help exactly on this kind of question.
for name in ["v3 · Examples", "v4 · Steps"]:
    # What: Try the version with examples, then the one that asks for steps first. Why: compare the answer and its cost with and without step-by-step working.
    v = prompts.VERSIONS[name]
    # What: Get that version's system prompt. Why: the only thing that changes between the two runs.
    r = providers.run(MODEL, providers.Request(user=multi, system=v["system"],
                                               documents=[("duplicate-payments", presets.ARTICLES["duplicate-payments"])]))
    # What: Ask the question with the duplicate-payments article. Why: the facts are the same for both, so differences come from the instructions.
    print(f"--- {name}: {r.output_tokens} output tokens, {models.usd(r.cost_usd)}\\n{r.text}\\n")
    # What: Print the version, output tokens, cost, and the answer. Why: working through steps writes more tokens; check whether the better answer is worth the price.'''),
    code('''hard = [r for r in ladder[-1]["rows"] if r["hard"]]
# What: Take the hard questions from the steps-first version (v4). Why: hard questions are where steps should help.
before = [r for r in ladder[-2]["rows"] if r["hard"]]
# What: Take the same hard questions from the version before (v3). Why: the comparison without steps.
print(f"Hard questions right without steps: {sum(r['correct'] for r in before)}/{len(before)}, "
      f"with steps: {sum(r['correct'] for r in hard)}/{len(hard)}")
# What: Print how many hard questions each got right. Why: shows whether steps actually help on the questions that need them.
print(f"Cost per answer: {models.usd(ladder[-2]['cost_per_answer'])} -> {models.usd(ladder[-1]['cost_per_answer'])}")
# What: Print the cost per answer before and after. Why: steps cost more on every answer; the business decides if the gain is worth it.'''),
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
    # What: Compare a small model with the steps prompt against a bigger model with a simpler prompt. Why: a better prompt can let a cheaper model pass, which saves money on every answer.
    rep = evals.run_set(m, system=prompts.VERSIONS[v]["system"], examples=prompts.VERSIONS[v]["examples"])
    # What: Run the test set with that model and prompt. Why: the same test for both, so the comparison is fair.
    print(f"{models.get(m).label:40} {v:14} {rep['accuracy']:.0%} correct, {models.usd(rep['cost_per_answer'])} per answer "
          f"({', '.join(rep['providers'])})")
    # What: Print the model, prompt version, accuracy and cost per answer. Why: if the small model passes, there's no need to pay for the big one.'''),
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
    code('''from llmlab import quiz   # What: Load the quiz. Why: three quick questions show whether the main ideas stuck.
quiz.show(2)
# What: Show Lab 2's three questions. Why: answer them before reading on; recalling is what makes it stick.'''),
    code('''quiz.check(2, quiz.answers(2))
# What: Check the answers (here, the right ones) and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.''',
         '''quiz.check(2, "")      # your answers, e.g. "b a c"
# What: Check your answers and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.'''),
    code('''from llmlab import providers
# What: Load the model-calling helpers again. Why: so this cell also works if you run it on its own.
print(providers.spend_summary())      # what this notebook has cost so far
# What: Print what this notebook has spent on real API calls. Why: know what your experiments cost; a session budget also stops calls before they get expensive.'''),
    code('''from llmlab.playground import launch
# What: Load the playground: an app that does what this notebook did, with buttons instead of code. Why: colleagues who don't code can try the prompts and the test set themselves.
app = launch()   # What: Start it. Why: share the link with your team and agree the prompt together.
# To stop the app when you're done, run: app.close()'''),
    md("""
## Reflect

1. Who in your team should own the system prompt, and how would they know a change is safe to ship?
2. Your examples all come from English-speaking customers. What might go wrong for others?
3. Steps first raised accuracy and cost. For which PowerCo jobs is that worth it?

**Next:** Lab 3 counts and prices what you just built: tokens, context windows, and cost per month.
"""),
]
