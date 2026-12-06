"""Lab 1 · Choose the model: model selection (16), reasoning models (19), multimodal inputs (20),
open vs closed (21), free LLM APIs (22)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md

NAME = "01_choose_the_model"

CELLS = [
    md(f"""
# Lab 1 · Choose the model

{colab_badge(NAME)}

**Time:** about 75 minutes · **Level:** beginner · **Runs:** free with the offline demo; real answers with any key

PowerCo wants an assistant that answers questions like Asha's: *"I was charged twice for my bill on 2 Dec, two
payments of ₹1,200. Can you refund the duplicate?"* There are a dozen models to choose from, at prices up to
200 times apart. In this lab you choose one **with evidence**: rule out what can't do the job, test the rest on
the same questions, and pick the cheapest that passes. Then you see what *thinking* buys, send Asha's bank
statement as an image, and decide between renting a model and running your own.
"""),
    concept_header(1),
    md("""
| Part | You do | Concept | Time |
|---|---|---|---|
| A | Read the model cards; shortlist on hard requirements | 16 Model selection | 15 min |
| B | Test the shortlist on 17 known questions; pick the cheapest that passes | 16 Model selection | 20 min |
| C | Turn thinking up and down: what it costs, what it buys | 19 Reasoning models | 10 min |
| D | Send Asha's bank statement as an image | 20 Multimodal inputs | 10 min |
| E | Open vs closed, and the free ways to experiment | 21, 22 | 15 min |
| F | The same in the playground; share it | all five | 5 min |

Exercises are marked **✏️**. Each has a check: ✅ means done; ❌ gives a hint and uses a reference answer so
**Run all** always works. Solutions: `notebooks/solutions/`.
"""),
    md("## Setup"),
    code(SETUP),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · Read the cards

{concept_tag(16)}

Every model comes with a **card**: who makes it, the price per million tokens in and out, how much it can read
at once (context window), whether it reads images, and whether you can download the weights. Cards marked
*unverified* come from public listings: check the company's own page before you rely on a number.
"""),
    code('''import pandas as pd
from llmlab import models, keys, providers, choose, evals, checks, presets

pd.DataFrame([{"Model": m.label, "Company": m.company, "$/M in": m.price_in, "$/M out": m.price_out,
               "Context": f"{m.context_window:,}", "Images": "yes" if m.images else "no",
               "Weights": m.weights, "Verified": "yes" if m.verified else "unverified"}
              for k, m in models.MODELS.items() if k != "offline"])'''),
    md("""
Price is not quality. The cheapest model may be right for PowerCo, or useless. You find out in two steps:

1. **Rule out** models that can't do the job at all (a *hard requirement*: it must read screenshots, it must hold
   a 500-page manual, it must run on our own servers). No test needed.
2. **Test** what's left on your own questions (Part B).

**✏️ Exercise 1.** Write `shortlist(needs_images, min_context, max_price_out, open_weights, keys_only)`: the keys
of models that meet every requirement given, sorted by output price, then input price. Skip `"offline"`
(it's not a model). `open_weights=True` means only models you run yourself (`m.provider == "local"`);
`None` means either is fine. `keys_only`, if given, is a list of allowed keys.
"""),
    code('''def shortlist(needs_images=False, min_context=0, max_price_out=None, open_weights=None, keys_only=None):
    out = []
    for k, m in models.MODELS.items():
        if k == "offline":
            continue
        if needs_images and not m.images:
            continue
        if m.context_window < min_context:
            continue
        if max_price_out is not None and m.price_out > max_price_out:
            continue
        if open_weights is not None and (m.provider == "local") != open_weights:
            continue
        if keys_only is not None and k not in keys_only:
            continue
        out.append(k)
    return sorted(out, key=lambda k: (models.get(k).price_out, models.get(k).price_in))''',
         '''def shortlist(needs_images=False, min_context=0, max_price_out=None, open_weights=None, keys_only=None):
    out = []
    for k, m in models.MODELS.items():
        # TODO: skip "offline", then skip any model that misses a requirement:
        #   m.images, m.context_window, m.price_out, (m.provider == "local"), keys_only
        pass
    # TODO: sort by (price_out, price_in)
    return out'''),
    code('''shortlist = checks.check_shortlist(shortlist)
needs = dict(needs_images=True, min_context=200_000, max_price_out=12)
candidates = shortlist(**needs)
print("PowerCo needs: reads screenshots, holds 200K tokens, output under $12 per million")
print("Shortlist:", [models.get(k).label for k in candidates])'''),
    md("""
> **Takeaway (16), part 1:** hard requirements remove models without any testing. Everything else is a question
> of *quality for the price*, and only a test answers it.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · Test, don't guess

{concept_tag(16)}

A **test set** (also called an *eval* or *golden set*) is questions with known right answers. PowerCo's has 17:
14 the help articles answer (3 of them hard: they need two facts, or the right exception), and 3 they don't
(a good assistant says it doesn't know instead of inventing an answer).
"""),
    code('''pd.DataFrame([{"ID": g["id"], "Question": g["question"], "Must include": ", ".join(g["must_include"]) or "says it doesn't know",
               "Hard": "yes" if g["hard"] else "", "Source": g["source"] or "none"} for g in evals.GOLDEN])'''),
    md("""
Each answer is scored automatically: **correct** if it contains every required fact (or, for the 3 unanswerable
ones, says it doesn't know). The model gets the 3 most relevant articles and PowerCo's system prompt.

The next cell asks for keys you don't have yet (hidden input; press Enter to skip). Without keys, the **offline
demo** stands in: it shows how such a table is built and read, not which model is better.
"""),
    code('''test_models = ["haiku", "sonnet", "opus", "open"]
other_companies = ["gpt-small", "gemini-flash", "grok-fast"]   # optional: compare other companies' models too
USE_OTHER_COMPANIES = False                                     # set to True and give their keys when asked
if USE_OTHER_COMPANIES:
    test_models += other_companies
keys.need(*test_models)

reports = []
for m in test_models:
    rep = evals.run_set(m, system=presets.POWERCO_SYSTEM)
    reports.append(rep)
    print(f"{models.get(m).label:40} {rep['accuracy']:.0%} correct   answered by {', '.join(rep['providers'])}")
pd.DataFrame([evals.summary_row(r) for r in reports])'''),
    md("Look at *which* questions each model missed. The hard ones and the unanswerable ones separate models; "
       "the easy ones don't."),
    code('''misses = pd.DataFrame([{"Model": models.get(r["model"]).label, "Question": row["id"],
                        "Hard": row["hard"], "Answerable": row["answerable"], "Answer": row["answer"][:140]}
                       for r in reports for row in r["rows"] if not row["correct"]])
misses'''),
    md("""
**✏️ Exercise 2.** Write `cheapest_that_passes(reports, pass_mark)`: of the reports whose `accuracy` is at least
`pass_mark`, return the `model` with the lowest `cost_per_answer` (ties: lower `avg_latency_s`). Return `None` if
none passes.
"""),
    code('''def cheapest_that_passes(reports, pass_mark):
    passing = [r for r in reports if r["accuracy"] >= pass_mark]
    if not passing:
        return None
    return min(passing, key=lambda r: (r["cost_per_answer"], r["avg_latency_s"]))["model"]''',
         '''def cheapest_that_passes(reports, pass_mark):
    # TODO: keep reports with r["accuracy"] >= pass_mark; return the "model" of the cheapest
    #       (r["cost_per_answer"], then r["avg_latency_s"]); None if nothing passes
    raise NotImplementedError'''),
    code('''cheapest_that_passes = checks.check_cheapest_that_passes(cheapest_that_passes)
for mark in (0.7, 0.8, 0.9, 1.0):
    pick = cheapest_that_passes(reports, mark)
    print(f"Pass mark {mark:.0%}: {models.get(pick).label if pick else 'nothing passes: improve the prompt (Lab 2) or the data'}")'''),
    md("""
The pass mark is a **business decision**, not a technical one: what does a wrong answer cost PowerCo? A wrong
refund date annoys a customer; a wrong safety instruction is dangerous. Different jobs get different marks,
and often different models: a small model to sort tickets, a bigger one to write the reply.

**Better prompt or bigger model?** Lab 2 shows that a better prompt can lift a small model past a pass mark a
bigger model needed. Re-run the test whenever you change either.

> **Takeaway (16):** choose the **smallest model that passes your test**, per job. Re-test when the model, the
> prompt or the questions change.
"""),
    # ---------------------------------------------------------------- C
    md(f"""
## Part C · Thinking before answering

{concept_tag(19)}

**Reasoning models** write hidden working ("thinking") before the answer. You pay for those tokens as output
and wait for them, but they help on problems with several steps. Claude Opus 5.5 always thinks; on other models
you choose how hard they try with **effort** (`low` → `max`). Other companies call it *reasoning effort* or
*thinking level*; this repo translates.

Ask the hard question (two refunds, two different timelines) at low and high effort:
"""),
    code('''hard = next(g for g in evals.GOLDEN if g["id"] == "big-refund")
req = providers.Request(user=hard["question"], system=presets.POWERCO_SYSTEM,
                        documents=evals.retrieve(hard["question"]))
rows = []
for m in ["haiku", "sonnet", "opus"]:
    for effort in ["low", "high"]:
        r = providers.run(m, req.copy(effort=effort))
        rows.append({"Model": models.get(m).label, "Effort": effort, "Correct": evals.score(hard, r.text)["correct"],
                     "Output tokens": r.output_tokens, "Cost": models.usd(r.cost_usd), "Seconds": round(r.latency_s, 2),
                     "Answered by": r.provider})
print("Question:", hard["question"])
pd.DataFrame(rows)'''),
    md("""
Read the **output tokens** column: high effort writes many more tokens than you see in the answer. On an easy
question that's pure cost; on a hard one it can be the difference between right and wrong. Try it on an easy
question (`refund-time`) by changing the ID above.

> **Takeaway (19):** thinking buys accuracy on multi-step problems with money and time. Use low effort (or a
> non-reasoning model) for simple jobs, and test whether high effort actually helps yours.
"""),
    # ---------------------------------------------------------------- D
    md(f"""
## Part D · Send the screenshot

{concept_tag(20)}

Customers send screenshots. **Multimodal** models read images (and PDFs) along with the text. Here is Asha's
bank statement:
"""),
    code('''from IPython.display import Image, display
path = choose.statement_image("results/statement.png")
display(Image(path))'''),
    code('''req = providers.Request(user="Here's my statement. Was I charged twice? Can you refund the duplicate?",
                        system=presets.POWERCO_SYSTEM, image=path,
                        documents=[("duplicate-payments", presets.ARTICLES["duplicate-payments"])])
for m in ["haiku", "open"]:
    r = providers.run(m, req)
    print(f"--- {models.get(m).label} (images: {'yes' if models.get(m).images else 'no'}) · {r.input_tokens} tokens in")
    print(r.text)
    print("Notes:", "; ".join(r.notes), "\\n")'''),
    md("""
An image is turned into tokens too: a screenshot costs roughly as much as a few hundred to a couple of thousand
words, depending on its size. Send the smallest image that's still readable. A text-only model can't read it at
all, so "reads images" is a hard requirement for this job (Part A).

> **Takeaway (20):** images go in with the text, cost tokens, and need a model that reads them. Check the card.
"""),
    # ---------------------------------------------------------------- E
    md(f"""
## Part E · Rent or run your own?

{concept_tag(21, 22)}

**Closed** models (Claude, GPT, Gemini, Grok) are rented through an API: no servers, the strongest models, pay
per token, and your data goes to the provider. **Open-weight** models (Qwen, Llama, Mistral, ...) can be
downloaded and run on your own machines: data stays in, you pay for GPUs and the people who run them, and the
models you can afford to run are usually weaker.

Optional: load the small open model (Qwen2.5 0.5B; Colab: **Runtime → Change runtime type → T4 GPU**).
"""),
    code('''LOAD_OPEN_MODEL = False       # True to download (about 1 GB) and run it for real
if LOAD_OPEN_MODEL:
    print(providers.load_open_model())
    rep = evals.run_set("open", system=presets.POWERCO_SYSTEM)
    print(f"Open model on the test set: {rep['accuracy']:.0%} correct")
print(providers.mode())'''),
    md("""
When is running your own cheaper? A rented GPU costs the same per hour whether it answers 10 questions or
10,000; an API costs per question. So there's a **break-even volume**.

**✏️ Exercise 3.** Write `breakeven(api_cost_per_request, gpu_cost_per_hour, hours_per_day=24)`: requests a day
above which the GPU is cheaper (a GPU day's cost divided by the cost of one API request).
"""),
    code('''def breakeven(api_cost_per_request, gpu_cost_per_hour, hours_per_day=24):
    return gpu_cost_per_hour * hours_per_day / api_cost_per_request''',
         '''def breakeven(api_cost_per_request, gpu_cost_per_hour, hours_per_day=24):
    # TODO: the GPU's cost for a day, divided by one API request's cost
    raise NotImplementedError'''),
    code('''breakeven = checks.check_breakeven(breakeven)
gpu_per_hour = 1.20          # a rented mid-range GPU, roughly; check current prices
for m in ["haiku", "sonnet", "opus"]:
    per_request = models.get(m).price(400, 120)
    print(f"{models.get(m).label:40} ${per_request:.5f}/ticket -> the GPU wins above "
          f"{breakeven(per_request, gpu_per_hour):,.0f} tickets a day")'''),
    md("""
Against a cheap closed model, running your own rarely pays on cost alone, and the sum leaves out the
engineers, the monitoring and the quality gap. Teams run open models for other reasons: data that may not leave
the building, no dependence on one provider, or customising the model (Lab 7).

### Free ways to experiment (22)
"""),
    code('''pd.DataFrame(choose.FREE_OPTIONS, columns=["Option", "Cost", "Catch"])'''),
    md("""
Free tiers are for learning and prototypes. Before sending real customer messages, read the terms: some free
tiers may use your prompts to train models, and rate limits are low.

> **Takeaway (21, 22):** rent for the strongest models and no servers; run your own for control and privacy, at
> volume, or to customise. Free options are for learning, not for customer data.

### Break it: choosing by price alone
"""),
    code('''cheapest = shortlist(needs_images=True)[0]
by_price = next(r for r in reports if r["model"] == cheapest) if any(r["model"] == cheapest for r in reports) else None
print("Cheapest model that reads images:", models.get(cheapest).label)
if by_price:
    print(f"Its test score: {by_price['accuracy']:.0%}. Hard questions right: "
          f"{sum(x['correct'] for x in by_price['rows'] if x['hard'])}/{sum(x['hard'] for x in by_price['rows'])}")
print("Cheapest that PASSES 90%:", (lambda p: models.get(p).label if p else "none")(cheapest_that_passes(reports, 0.9)))'''),
    # ---------------------------------------------------------------- F
    md("""
## Part F · In the playground

- **🏁 Test set** tab: pick models and a system prompt, run all 17 questions, and see which is the cheapest that
  passes your mark.
- **🆚 Compare A/B** tab: put two models (from two companies, if you have the keys) side by side on one question;
  add the statement image; set effort.

`docs/guides/lab01_for_managers.md` is a 15-minute guide for colleagues who don't code.
"""),
    code('''from llmlab.playground import launch
app = launch()          # in Colab: a public link; elsewhere http://127.0.0.1:7860
# app.close()'''),
    md("""
## Reflect

1. PowerCo also wants to sort 50,000 incoming emails a day into *billing / outage / meter / moving*. Would you
   use the same model as for replies? How would you decide?
2. Your test set has 17 questions. What could go wrong if you choose a model on so few? What would you add?
3. Legal says customer messages must not leave the EU. Which parts of this lab's choice change?

**Next:** Lab 2 builds the prompt: system prompts, clear instructions, examples and steps, tested on this same
test set.
"""),
]
