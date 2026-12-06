"""Lab 6 · Check the answer: hallucinations (14), grounding with IDs (15)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md

NAME = "06_check_the_answer"

CELLS = [
    md(f"""
# Lab 6 · Check the answer

{colab_badge(NAME)}

**Time:** about 70 minutes · **Level:** intermediate · **Runs:** free with the offline demo; real answers with any key

A wrong answer that *sounds* wrong is easy to catch. The dangerous ones sound exactly like right ones:
*"Duplicate charges are usually reversed within 3 to 5 business days."* Fluent, specific, confident, and not
PowerCo's policy. In this lab you make the model show its sources, check every claim against them
automatically, and stop unsupported claims before they reach Asha.
"""),
    concept_header(6),
    md("""
| Part | You do | Concept | Time |
|---|---|---|---|
| A | See confident wrong answers; spot invented numbers | 14 Hallucinations | 15 min |
| B | Give sources with IDs; check every claim against its source | 15 Grounding with IDs | 25 min |
| C | Guard the reply; measure the trade-off | 14, 15 | 15 min |
| D | Break it: what grounding doesn't catch | 14, 15 | 10 min |
| E | The same in the playground | both | 5 min |

Exercises are marked **✏️**. Each has a check: ✅ means done; ❌ gives a hint and uses a reference answer so
**Run all** always works. Solutions: `notebooks/solutions/`.
"""),
    md("## Setup"),
    code(SETUP),
    code('''import pandas as pd
from llmlab import grounding, evals, providers, presets, models, keys, checks

MODEL = "haiku"          # try other companies' models too; you'll be asked for a key
keys.need(MODEL)'''),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · Fluent, confident, wrong

{concept_tag(14)}

A model writes the most likely continuation of the text. Asked about PowerCo's policy without being shown it,
it writes what such policies *usually* say. That's a **hallucination**: not a bug in one model, but what any
model does when it has to fill a gap.
"""),
    code('''ungrounded = "You are PowerCo's customer support assistant. Be brief and helpful."
rows = []
for item in [g for g in evals.GOLDEN if g["id"] in ("duplicate", "late-fee", "compensation", "exit-fee", "student")]:
    r = providers.run(MODEL, providers.Request(user=item["question"], system=ungrounded))
    rows.append({"Question": item["question"], "Answer": r.text,
                 "PowerCo's policy says": ", ".join(item["must_include"]) or "(nothing: not in the articles)",
                 "Right?": "✅" if evals.score(item, r.text)["correct"] else "❌", "Answered by": r.provider})
pd.DataFrame(rows)'''),
    md("""
Nothing in the wording warns you. A real model may be more careful than the offline demo, and may say it doesn't
know PowerCo's specific policy, but you can't rely on that, and you can't read every answer.

Numbers are the easiest thing to check automatically. Everything below starts from them.

**✏️ Exercise 1.** Write `numbers(text)`: the set of numbers in a text, written one way. Use
`grounding.NUMBER.findall(text)`, then remove commas and a trailing full stop, so `"₹1,200"` and `"₹1200."`
both become `"₹1200"`.
"""),
    code('''def numbers(text):
    return {n.replace(",", "").rstrip(".") for n in grounding.NUMBER.findall(text)}''',
         '''def numbers(text):
    # TODO: grounding.NUMBER.findall(text); remove "," and a trailing "."; return a set
    raise NotImplementedError'''),
    code('''numbers = checks.check_numbers(numbers)
known = set().union(*(numbers(t) for t in presets.ARTICLES.values()))
for r in rows:
    made_up = sorted(n for n in numbers(r["Answer"]) if n not in known)
    print(f"{r['Question'][:55]:57} invented numbers: {made_up or '-'}")'''),
    md("""
> **Takeaway (14):** a model fills gaps with plausible text. The more specific and confident it sounds, the more
> it needs checking.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · Sources with IDs, and a citation for every claim

{concept_tag(15)}

**Grounding** means giving the model the documents and requiring every claim to point to one. Two things make it
checkable: each document has an **ID**, and the system prompt asks for the ID in square brackets after each fact
(and "I don't know" when the documents don't say).
"""),
    code('''print(presets.POWERCO_SYSTEM)
question = "I was charged twice for my bill. When do I get the duplicate back?"
docs = evals.retrieve(question, k=3)
print("\\nDocuments sent:", [d for d, _ in docs])
r = providers.run(MODEL, providers.Request(user=question, system=presets.POWERCO_SYSTEM, documents=docs))
print("\\nAnswer:", r.text)'''),
    md("""
Now check it. Split the answer into **claims** (sentences), and for each one ask: does it cite a source, was that
source given, and does the source actually say this?

**✏️ Exercise 2.** Write `is_supported(claim, source)`: `True` if every number in the claim is in the source
(use your `numbers`) **and** at least half of the claim's content words are in the source. Content words:
`sim.words(claim)`, minus `sim.STOP`, longer than 2 letters. Compare with `sim.words(source)`.
"""),
    code('''from llmlab import sim

def is_supported(claim, source):
    if not numbers(claim) <= numbers(source):
        return False
    content = {w for w in sim.words(claim) if w not in sim.STOP and len(w) > 2}
    if not content:
        return True
    return len(content & sim.words(source)) / len(content) >= 0.5''',
         '''from llmlab import sim

def is_supported(claim, source):
    # TODO: False if a number in the claim isn't in the source
    # TODO: content words of the claim; True if at least half are in sim.words(source)
    raise NotImplementedError'''),
    code('''is_supported = checks.check_is_supported(is_supported)
pd.DataFrame(grounding.check_answer(r.text, docs, support=is_supported))'''),
    md("Try it on an answer with the classic mistakes:"),
    code('''bad = ("PowerCo reverses duplicate charges within 5 working days [duplicate-payments]. "
       "The money is usually back within 3 working days [duplicate-payments]. "
       "You will also get a $10 goodwill credit [refunds]. "
       "Most banks show the reversal the next day.")
pd.DataFrame(grounding.check_answer(bad, docs, support=is_supported))'''),
    md("""
One claim is fine. Three kinds of failure, all caught without reading: a **wrong number** with a real citation, a citation to a
source **it wasn't given**, and a claim with **no citation**. Real systems use the same idea with stronger
checks (often a second model as the judge), but the principle is this simple: no source, no claim.

The same answer, marked by an AI grader (Lab 1, Part B). It reads the whole answer against the article, so it
also catches what word overlap misses, like a claim that says the opposite:
"""),
    code('''from llmlab import judge
item = next(g for g in evals.GOLDEN if g["id"] == "duplicate")
for text in [bad, "PowerCo does not reverse duplicate charges within 5 working days [duplicate-payments]."]:
    v = judge.judge(item, text, MODEL)
    print(("✅" if v["correct"] else "❌"), v["reason"], f"({v['judged_by']})")'''),
    md("""

> **Takeaway (15):** give sources with IDs, require a citation for every claim, and check that the cited source
> says it. Grounding turns "trust me" into something a program can verify.
"""),
    # ---------------------------------------------------------------- C
    md(f"""
## Part C · Guard the reply

{concept_tag(14, 15)}

Checking is only useful if something happens next. A **guard** sits between the model and the customer.

**✏️ Exercise 3.** Write `guard(answer, documents)`: run `grounding.check_answer(answer, documents,
support=is_supported)`; keep `claim [cites]` (the row's claim, a space, its cites in square brackets) for every
row that is `ok`, joined with spaces; if nothing is
left, return `grounding.FALLBACK`.
"""),
    code('''def guard(answer, documents):
    kept = [f"{x['claim']} [{x['cites']}]" for x in grounding.check_answer(answer, documents, support=is_supported) if x["ok"]]
    return " ".join(kept) if kept else grounding.FALLBACK''',
         '''def guard(answer, documents):
    # TODO: rows = grounding.check_answer(answer, documents, support=is_supported)
    # TODO: keep f"{claim} [{cites}]" for ok rows; join; grounding.FALLBACK if none
    raise NotImplementedError'''),
    code('''guard = checks.check_guard(guard)
print("Before:", bad)
print("After: ", guard(bad, docs))'''),
    md("Now the whole test set, three ways, on the models you choose:"),
    code('''rows = []
for m in [MODEL, "sonnet", "open"]:
    for rep in grounding.compare_grounding(m):
        rows.append({"Model": models.get(m).label, "Setup": rep["label"], "Correct": f"{rep['accuracy']:.0%}",
                     "Wrong but confident": f"{rep['wrong_and_confident']:.0%}",
                     "Invented numbers": f"{rep['invented_rate']:.0%}", "Answered by": ", ".join(rep["providers"])})
pd.DataFrame(rows)'''),
    md("""
Read the **wrong but confident** column: that's the risk to PowerCo. Documents and rules cut it sharply. The
guard cuts it further, but on a model that forgets to cite (the small open model) it also throws away correct
answers, so *correct* drops and more customers hear "I don't know". That's a business trade-off: a wrong refund
promise may cost more than a phone call. Decide it per job, with numbers like these.
"""),
    # ---------------------------------------------------------------- D
    md(f"""
## Part D · Break it: what grounding doesn't catch

{concept_tag(14, 15)}

**1. The right source, the wrong question.** PowerCo sells only electricity. Ask about gas:
"""),
    code('''item = next(g for g in evals.GOLDEN if g["id"] == "gas-price")
d = evals.retrieve(item["question"])
r = providers.run(MODEL, providers.Request(user=item["question"], system=presets.POWERCO_SYSTEM, documents=d))
print("Q:", item["question"]); print("A:", r.text)
pd.DataFrame(grounding.check_answer(r.text, d, support=is_supported))'''),
    md("""
Every claim can be "supported" and the answer still be wrong: it answers a question that wasn't asked. Checking
claims against sources is necessary, not sufficient; keep the test set (Lab 1) with unanswerable questions.

**2. An outdated source.** Grounding is only as good as the documents:
"""),
    code('''old = ("refunds-2023", "## Old refund policy\\nA refund takes up to 21 working days to be paid back to your bank account.")
q = "How long does a refund take?"
r = providers.run(MODEL, providers.Request(user=q, system=presets.POWERCO_SYSTEM, documents=[old]))
print("A:", r.text)
pd.DataFrame(grounding.check_answer(r.text, [old], support=is_supported))'''),
    md("""
"Supported by its source", and wrong. Keep documents current, remove old versions, and include dates or status
in what you send.

> **Takeaway (14, 15):** grounding makes answers checkable; it doesn't make them true. Current sources, a
> citation for every claim, an automatic check, a guard, and a test set with questions you *can't* answer.
"""),
    # ---------------------------------------------------------------- E
    md("""
## Part E · In the playground

The **✅ Check the answer** tab: write or generate an answer, see every claim's verdict, and see what the guard
lets through. It also runs the with/without-documents comparison on any model. The **🆚 Compare A/B** preset
*Grounding: no documents vs the policy* shows the difference on one question.

`docs/guides/lab06_for_managers.md` is a 15-minute guide for colleagues who don't code.
"""),
    code('''from llmlab.playground import launch
app = launch()
# app.close()'''),
    md("""
## Reflect

1. Which PowerCo answers would you never send without a citation check? Which could go without?
2. Who should own the help articles the model cites, and how quickly must a policy change reach them?
3. The guard made the open model say "I don't know" much more often. When is that the right outcome?

**Next:** Lab 7 makes it cheaper and more on-brand: quantization, LoRA, QLoRA and distillation.
"""),
]
