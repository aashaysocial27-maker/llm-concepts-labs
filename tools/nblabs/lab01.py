"""Lab 1 · Choose the model: model selection (16), reasoning models (19), multimodal inputs (20),
open vs closed (21), free LLM APIs (22)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md

NAME = "01_choose_the_model"

CELLS = [
    md(f"""
# Lab 1 · Choose the model

{colab_badge(NAME)}

**Time:** about 95 minutes · **Level:** beginner · **Runs:** free with the offline demo; real answers with any key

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
| B | Test the shortlist on 69 known questions; pick the cheapest that passes; an AI grader; how sure can you be? | 16 Model selection | 40 min |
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
# What: Load pandas, the tool that shows data as tables you can read like a spreadsheet. Why: choosing between a dozen models is a comparison job, and a table puts the trade-offs side by side.
from llmlab import models, keys, providers, choose, evals, checks, presets
# What: Load this course's helpers: model cards, API keys, the code that calls each company, the test set and checks. Why: they hide the plumbing, so your time goes on the business decision, not on wiring up five different APIs.

pd.DataFrame([{"Model": m.label, "Company": m.company,
               "$/M in": m.price_in, "$/M out": m.price_out,      # dollars per million tokens read / written
               "Context": f"{m.context_window:,}",               # how many tokens it can read at once
               "Images": "yes" if m.images else "no",            # can it read screenshots?
               "Weights": m.weights,                              # can you download it and run it yourself?
               "Verified": "yes" if m.verified else "unverified"} # unverified = from public listings: double-check
              for k, m in models.MODELS.items() if k != "offline"])
# What: Build one row per model card: company, prices, context window, images, open weights, and whether it's verified. Why: this is the shortlist meeting on one screen: what each option costs and what it can do, before any testing.'''),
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
    # What: Define the filter: give it PowerCo's hard requirements, get back the models that meet every one. Why: hard requirements rule models out for free. There's no point paying to test a model that can't do the job.
    out = []   # What: Start an empty shortlist. Why: a model goes on it only after clearing every requirement below.
    for k, m in models.MODELS.items():
        # What: Go through every model card in turn (k is its short name, m its card). Why: every option gets exactly the same checks, so the shortlist is fair and easy to defend.
        if k == "offline":
            # What: Skip the offline demo. Why: it's a stand-in that lets the notebook run without keys, not a model PowerCo could buy.
            continue
        if needs_images and not m.images:
            # What: Skip it if we need images and it can't read them. Why: customers send screenshots of bills and bank statements; a text-only model can't help them.
            continue
        if m.context_window < min_context:
            # What: Skip it if it can't read enough text at once (its context window is too small). Why: long help articles and conversation history must fit, or it answers without the facts.
            continue
        if max_price_out is not None and m.price_out > max_price_out:
            # What: Skip it if its output price is over budget. Why: at a million answers a day, a fraction of a cent per answer decides whether the service pays.
            continue
        if open_weights is not None and (m.provider == "local") != open_weights:
            # What: Skip it if it doesn't match the hosting choice: run it ourselves (open weights) or rent it (closed). Why: some data may not leave the building; that's a legal decision, and it rules models in or out.
            continue
        if keys_only is not None and k not in keys_only:
            # What: Skip it if it isn't on the approved list. Why: purchasing may only allow companies we already have a contract with.
            continue
        out.append(k)
        # What: It met every requirement: put it on the shortlist. Why: these are the only models worth spending test money on.
    return sorted(out, key=lambda k: (models.get(k).price_out, models.get(k).price_in))
    # What: Sort by output price, then input price, cheapest first. Why: output tokens cost several times more than input tokens, so output price drives the bill.''',
         '''def shortlist(needs_images=False, min_context=0, max_price_out=None, open_weights=None, keys_only=None):
    # What: Define the filter: give it PowerCo's hard requirements, get back the models that meet every one. Why: hard requirements rule models out for free. There's no point paying to test a model that can't do the job.
    out = []   # What: Start an empty shortlist. Why: a model goes on it only after clearing every requirement.
    for k, m in models.MODELS.items():
        # What: Go through every model card in turn (k is its short name, m its card). Why: every option gets exactly the same checks, so the shortlist is fair and easy to defend.
        # TODO: skip "offline", then skip any model that misses a requirement:
        #   m.images, m.context_window, m.price_out, (m.provider == "local"), keys_only
        #   Why: each check you add removes models that can't do PowerCo's job, before any money goes on testing.
        pass
    # TODO: sort by (price_out, price_in)
    #   Why: cheapest first, so the first model that passes the test later is also the cheapest one.
    return out'''),
    code('''shortlist = checks.check_shortlist(shortlist)
# What: Wrap your function in the course's checker: it tries it on cases with known answers and shows ✅ or ❌. Why: test a tool on known cases before you trust it with a real decision.
needs = dict(needs_images=True, min_context=200_000, max_price_out=12)
# What: Write down PowerCo's three hard requirements: reads screenshots, holds 200K tokens, output under $12 per million. Why: these come from the business (customers' screenshots, long articles, the budget), not from the tech team.
candidates = shortlist(**needs)
# What: Run the filter with those requirements. Why: this gives the models worth paying to test in Part B.
print("PowerCo needs: reads screenshots, holds 200K tokens, output under $12 per million")
# What: Print the requirements in plain words. Why: anyone reading the result should see which rules produced it.
print("Shortlist:", [models.get(k).label for k in candidates])
# What: Print the shortlist by model name. Why: this is the list you'd take to your manager. Every model on it can do the job; quality decides the rest.'''),
    md("""
> **Takeaway (16), part 1:** hard requirements remove models without any testing. Everything else is a question
> of *quality for the price*, and only a test answers it.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · Test, don't guess

{concept_tag(16)}

A **test set** (also called an *eval* or *golden set*) is questions with known right answers. PowerCo's has 69,
of seven kinds, because customers don't all ask the same way:

| Kind | Example | Why it's there |
|---|---|---|
| plain | *How much is a paper bill?* | the everyday questions |
| paraphrase | *Do I have to ask for my credit back?* | the same facts, in the customer's words |
| multi-step | *It's been 7 working days and my duplicate still isn't back. What now?* | needs two facts, or the exception |
| calculation | *How much does 40 kWh cost overnight on EV Night?* | needs a sum, not just a lookup |
| messy | *pls help!!! charged TWICE 4 same bill* | typos, capitals, text speak |
| hinglish | *mera refund kab tak aayega?* | mixed Hindi and English, common in PowerCo's market |
| unanswerable | *Do you pay interest on a credit balance?* | not in the articles: a good assistant says it doesn't know |
"""),
    code('''from collections import Counter
# What: Load Counter, a tool that counts how often each value appears. Why: we want to see the mix of question kinds in one line.
print(Counter(g["kind"] for g in evals.GOLDEN))
# What: Count the test questions of each kind (plain, paraphrase, Hinglish, ...). Why: a test set should look like real customers. If a kind is missing, you can't know how the model handles it.'''),
    code('''pd.DataFrame([{"ID": g["id"], "Question": g["question"], "Must include": ", ".join(g["must_include"]) or "says it doesn't know",
               "Hard": "yes" if g["hard"] else "", "Source": g["source"] or "none"} for g in evals.GOLDEN])
# What: Show every test question, the facts a right answer must include, whether it's hard, and its source article. Why: read the test set yourself. It should ask what customers really ask, or a high score means nothing.'''),
    md("""
Each answer is scored automatically: **correct** if it contains every required fact (or, for the unanswerable
ones, says it doesn't know). The model gets the 3 most relevant articles and PowerCo's system prompt.

The next cell asks for keys you don't have yet (hidden input; press Enter to skip). Without keys, the **offline
demo** stands in: it shows how such a table is built and read, not which model is better.
"""),
    code('''test_models = ["haiku", "sonnet", "opus", "open"]
# What: The models to test: Claude Haiku, Sonnet and Opus, and the small open model. Why: small, medium, large and self-hosted are the four kinds of option PowerCo could choose from.
other_companies = ["gpt-small", "gemini-flash", "grok-fast"]   # optional: compare other companies' models too
# What: Other companies' models you could add to the comparison. Why: comparing vendors keeps the choice honest, and gives PowerCo a fallback if one provider fails or raises prices.
USE_OTHER_COMPANIES = False                                     # set to True and give their keys when asked
# What: The switch for that comparison; off by default. Why: each company needs its own key and its own bill, so including them is your choice.
if USE_OTHER_COMPANIES:
    # What: If the switch is on, add the other companies' models to the test list. Why: same questions and same marking for everyone, so the comparison is fair.
    test_models += other_companies
keys.need(*test_models)
# What: Make sure there's a key for each model: it asks for missing ones (hidden input), or the offline demo stands in. Why: a key is how a provider bills you. It's never typed into a cell, so sharing the notebook never shares it.

reports = []
# What: Start an empty list for each model's report card. Why: we keep every result, so the models can be compared side by side afterwards.
for m in test_models:
    # What: Test each model in turn. Why: each one gets the same 69 questions, the same instructions and the same marking.
    rep = evals.run_set(m, system=presets.POWERCO_SYSTEM)
    # What: Ask it all 69 questions with PowerCo's instructions (the system prompt), and mark every answer. Why: this is the test that replaces guessing. With real keys it costs a few cents per model.
    reports.append(rep)
    # What: Keep its report card. Why: the decision needs all of them together, not just the last one.
    print(f"{models.get(m).label:40} {rep['accuracy']:.0%} correct   answered by {', '.join(rep['providers'])}")
    # What: Print its score, and who actually answered: the real model, or the offline demo standing in. Why: always know what produced a number before you act on it. Offline demo scores are not evidence.
pd.DataFrame([evals.summary_row(r) for r in reports])
# What: Show all report cards as one table: accuracy, cost per answer and speed. Why: quality, cost and speed are the three things the business trades off against each other.'''),
    md("Look at *which* questions each model missed. The hard ones and the unanswerable ones separate models; "
       "the easy ones don't."),
    code('''misses = pd.DataFrame([{"Model": models.get(r["model"]).label, "Question": row["id"],
                        "Hard": row["hard"], "Answerable": row["answerable"], "Answer": row["answer"][:140]}
                       for r in reports for row in r["rows"] if not row["correct"]])
# What: List every question a model got wrong: whether it was hard, whether it could be answered, and the answer's start. Why: the score says how many were wrong; the misses say which customers got a bad answer, and that's what you fix.
misses
# What: Show that list. Why: read real wrong answers. They show whether a miss is harmless wording or a wrong promise to a customer.'''),
    md("""
**✏️ Exercise 2.** Write `cheapest_that_passes(reports, pass_mark)`: of the reports whose `accuracy` is at least
`pass_mark`, return the `model` with the lowest `cost_per_answer` (ties: lower `avg_latency_s`). Return `None` if
none passes.
"""),
    code('''def cheapest_that_passes(reports, pass_mark):
    # What: Define the decision rule: of the models that reach the pass mark, pick the cheapest. Why: this is the rule for the whole lab: the smallest model that is good enough, job by job.
    passing = [r for r in reports if r["accuracy"] >= pass_mark]
    # What: Keep only the models whose accuracy is at least the pass mark. Why: a cheap model that gives wrong answers costs more in complaints and refunds than it saves.
    if not passing:
        # What: If none passed, answer None. Why: "nothing is good enough" is a real answer. It means fix the prompt or the data, not quietly lower the bar.
        return None
    return min(passing, key=lambda r: (r["cost_per_answer"], r["avg_latency_s"]))["model"]
    # What: Return the cheapest per answer; if two cost the same, the faster one. Why: cost is paid on every answer, and speed is how long every customer waits.''',
         '''def cheapest_that_passes(reports, pass_mark):
    # What: Define the decision rule: of the models that reach the pass mark, pick the cheapest. Why: this is the rule for the whole lab: the smallest model that is good enough, job by job.
    # TODO: keep reports with r["accuracy"] >= pass_mark; return the "model" of the cheapest
    #       (r["cost_per_answer"], then r["avg_latency_s"]); None if nothing passes
    #   Why: good enough first, then cheapest. A cheap model that fails customers costs more than it saves.
    raise NotImplementedError'''),
    code('''cheapest_that_passes = checks.check_cheapest_that_passes(cheapest_that_passes)
# What: Wrap your function in the checker. Why: as before, prove it on known cases before it makes a real choice.
for mark in (0.7, 0.75, 0.8, 0.9):
    # What: Try four pass marks, from 70% to 90%. Why: the pass mark is a business decision. Seeing the pick change helps you agree it with the business.
    pick = cheapest_that_passes(reports, mark)
    # What: Find the cheapest model that reaches this mark. Why: a stricter mark usually means a pricier model; this shows exactly where the price steps up.
    print(f"Pass mark {mark:.0%}: {models.get(pick).label if pick else 'nothing passes: improve the prompt (Lab 2) or the data'}")
    # What: Print the pick, or what to do if nothing passes. Why: when no model is good enough, the fix is usually a better prompt or better articles, not a bigger model.'''),
    md("""
The pass mark is a **business decision**, not a technical one: what does a wrong answer cost PowerCo? A wrong
refund date annoys a customer; a wrong safety instruction is dangerous. Different jobs get different marks,
and often different models: a small model to sort tickets, a bigger one to write the reply.

**Better prompt or bigger model?** Lab 2 shows that a better prompt can lift a small model past a pass mark a
bigger model needed. Re-run the test whenever you change either.

> **Takeaway (16):** choose the **smallest model that passes your test**, per job. Re-test when the model, the
> prompt or the questions change.
"""),
    md(f"""
### Who marks the marker? An AI grader

{concept_tag(16)}

The scores above come from a simple rule: an answer is correct if it contains the exact phrase, such as
*"10 working days"*. Here are 26 answers that people marked by hand. See how often the rule agrees with them:
"""),
    code('''from llmlab import judge
# What: Load the AI grader (the "judge"): a model that marks answers the way a person would. Why: exact-phrase marking fails right answers worded differently. A judge reads meaning, at a cost per answer.
JUDGE_MODEL = "haiku"     # the grader; a different company's model avoids it favouring its own answers
# What: Choose the model that does the marking. Why: a small model keeps marking cheap. Ideally use another company's, so it doesn't favour its own family.
keys.need(JUDGE_MODEL)
# What: Make sure there's a key for the grader. Why: every mark is a real model call, billed like an answer.
rows, summary = judge.agreement_table(JUDGE_MODEL)
# What: Mark 26 answers that people already marked by hand, three ways: exact phrase, simple rules, and the judge. Why: trust a grader only as far as it agrees with people. This measures that before you rely on it.
mark = lambda b: "✅" if b else "❌"
# What: A tiny helper that turns True / False into ✅ / ❌. Why: ticks and crosses are quicker to scan than words.
pd.DataFrame([{"Answer": r["answer"], "People": mark(r["people"]), "Exact phrase": mark(r["exact"]),
               "Judge": mark(r["judge"]), "Judge's reason": r["judge_reason"], "Why people marked it so": r["why"]}
              for r in rows])
# What: Show each answer with the people's mark, both automatic marks, and the reasons. Why: where they disagree shows exactly which kind of answer each grader gets wrong.'''),
    code('''pd.DataFrame([{"Grader": {"exact": "Exact phrase", "rules": "Rules (no key)", "judge": f"Judge: {rows[0]['judged_by']}"}[g],
               "Agrees with people": f"{v['agree']:.0%}", "Kappa (1 = perfect, 0 = chance)": f"{v['kappa']:.2f}",
               "Passes wrong answers": v["passes_wrong"], "Fails right answers": v["fails_right"]}
              for g, v in summary.items()])
# What: Sum up each grader: how often it agrees with people, its kappa (agreement beyond luck), and its two mistakes. Why: passing a wrong answer is worse than failing a right one: the wrong one reaches a customer as a promise.'''),
    md("""
The exact-phrase rule fails right answers written differently (*ten working days*, *a fortnight*, *12 cents*).
Worse, it **passes wrong answers** that contain the phrase plus an invented promise, or that say the opposite.
A **judge model** gets the question, the article, the required facts and the answer, and returns a mark with a
reason (as JSON, with a schema: Lab 5). With no key, a few rules stand in for it and are labelled that way.

Use a judge carefully:
- **Check it against people first**, as above, on a few dozen answers. Trust it only as far as it agrees.
- **Give it a reference** (the article and the required facts), and ask for the reason *before* the mark.
- **Known biases:** judges favour longer answers, the first of two answers shown, and answers from their own
  model family. Mark one answer at a time against a reference; use a different company's model to judge.
- **It costs calls:** one per answer, on top of the answer itself.

Now mark the test set with the judge instead of exact phrases:
"""),
    code('''for m in ["haiku", "sonnet"]:
    # What: Test two models again, this time marked by the judge. Why: see whether the choice of model changes once the marking is closer to a person's.
    rep = evals.run_set(m, system=presets.POWERCO_SYSTEM, scorer=judge.scorer(JUDGE_MODEL))
    # What: Run the 69 questions, with the judge marking each answer (one extra model call per answer). Why: better marking costs money. It's worth it when exact-phrase marking would mislead the decision.
    exact = sum(r["exact_correct"] for r in rep["rows"]) / rep["n"]
    # What: Work out the exact-phrase score for the same answers. Why: same answers, two markers, so any gap between the scores comes from the marking alone.
    print(f"{models.get(m).label:40} exact phrase {exact:.0%}  judge {rep['accuracy']:.0%}  "
          f"(marked by {rep['rows'][0]['judged_by']})")
    # What: Print both scores and who did the marking. Why: if the offline rules stood in for the judge, you need to know before you quote the number.'''),
    md("""
> **Takeaway (16):** your test is only as good as its marking. An AI grader reads answers the way a person
> would; check its marks against people's before you rely on it.
"""),
    md(f"""
### How sure can you be?

{concept_tag(16)}

A score from 69 questions is an *estimate*. Ask a different 69 and it moves. Before you switch every customer
to the cheaper model, check three things.

**1. A range, not a number.** If a model got 50 of 69 right, the true rate across all customer questions is
probably (95% of the time) somewhere in this range:
"""),
    code('''rows = []   # What: Start an empty table. Why: one row per model, each with its range.
for r in reports:
    # What: Go through each model's report card. Why: every model gets a range, not just the one we hope to pick.
    k, n = sum(x["correct"] for x in r["rows"]), r["n"]
    # What: Count its right answers (k) and the number of questions (n). Why: how sure we can be depends on both: 50 right out of 69 is less certain than 500 out of 690.
    low, high = evals.wilson(k, n)
    # What: Work out the range its true accuracy is probably in (95% of the time), using the Wilson method. Why: 69 questions are a sample of what customers ask; the range shows how far the real rate could be.
    rows.append({"Model": models.get(r["model"]).label, "Correct": f"{k}/{n} = {k/n:.0%}",
                 "Probably between": f"{low:.0%} and {high:.0%}"})
    # What: Add a row: the score and its range. Why: "72%, probably between 60% and 81%" stops anyone over-reading a small gap between models.
pd.DataFrame(rows)
# What: Show the table. Why: overlapping ranges are your warning that the test can't yet separate those models.'''),
    md("""
The ranges overlap. With 17 questions they would be about twice as wide; with 300, about half. A 3-point gap
between two models means little on a set this size.

**2. Is A really better than B?** Resample the questions thousands of times (the *bootstrap*) and count how often
each model comes out ahead. Because both models answered the *same* questions, this is sharper than comparing
the two ranges.
"""),
    code('''by_model = {r["model"]: r for r in reports}
# What: Index the report cards by model name. Why: we're about to compare particular pairs of models.
for a, b in [("sonnet", "haiku"), ("opus", "sonnet")]:
    # What: Compare two pairs: Sonnet against Haiku, and Opus against Sonnet. Why: each step up costs more. The question is whether the next model up is really better.
    if a in by_model and b in by_model:
        # What: Only if both models in the pair were tested. Why: skip pairs you didn't run, instead of stopping with an error.
        d = evals.bootstrap_diff(by_model[a], by_model[b])
        # What: Resample the questions thousands of times and see how the gap between the two moves (the bootstrap). Why: it tells you whether paying for the bigger model buys a real improvement or just noise.
        print(f"{models.get(a).label} vs {models.get(b).label}: gap {d['gap']:+.0%} (95% range {d['low']:+.0%} to "
              f"{d['high']:+.0%}); ahead in {d['a_better']:.0%} of resamples")
        # What: Print the gap, its range, and how often the first model came out ahead. Why: a range that includes 0 means "not proven": don't pay more, or switch, until you've tested more.'''),
    md("""
If the range for the gap includes 0, you haven't shown a difference: add questions before you pay for the bigger
model (or before you drop it).

**3. Where are the misses?** One accuracy number hides *which* customers get bad answers:
"""),
    code('''pd.DataFrame([{"Model": models.get(r["model"]).label,
               **{kind: f"{c}/{n}" for kind, (c, n) in evals.by_kind(r).items()}} for r in reports])
# What: For each model, show right answers by kind of question (plain, Hinglish, messy, ...). Why: one overall score can hide that a whole group of customers, like Hinglish speakers, gets worse answers.'''),
    md("""
Look for a kind where every model struggles (a gap in the articles, or in the prompt) and a kind where one model
is much worse (Hinglish questions can matter more to PowerCo than the overall score suggests).

**4. Run it again.** Real models can answer differently each time. Run the same test three times; if the score
moves by more than a few points, judge on the average, and lower the temperature where the model accepts it.
The offline demo gives the same answers every time, so with no key all three runs match.
"""),
    code('''REPEAT_MODEL = "haiku"     # any model you have a key for
# What: Pick the model to run again. Why: one model is enough to see how much scores wobble from run to run.
runs = evals.repeat(REPEAT_MODEL, times=3, system=presets.POWERCO_SYSTEM)
# What: Run the whole test three times on it. Why: real models can answer differently each time, so a single run might be lucky or unlucky.
print(models.get(REPEAT_MODEL).label, "three runs:", ", ".join(f"{r['accuracy']:.0%}" for r in runs),
      "| answered by", ", ".join(runs[0]["providers"]))
# What: Print the three scores and who answered. Why: if they move by more than a few points, decide on the average, never on the best run.'''),
    md("""
> **Takeaway (16):** a test-set score is an estimate. Report a range, check that a gap is bigger than the noise,
> read the misses by kind, and re-run before you decide.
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
# What: Pick the hard test question: two refunds with two different timelines. Why: thinking helps on problems with several steps; an easy question wouldn't show any difference.
req = providers.Request(user=hard["question"], system=presets.POWERCO_SYSTEM,
                        documents=evals.retrieve(hard["question"]))
# What: Build the request: the question, PowerCo's instructions, and the most relevant help articles. Why: the same set-up as the test, so only the model and the effort change.
rows = []   # What: Start an empty table. Why: one row per model and effort level.
for m in ["haiku", "sonnet", "opus"]:
    # What: Try each Claude model, smallest to largest. Why: see whether a small model that thinks harder can match a big model that doesn't.
    for effort in ["low", "high"]:
        # What: Try low effort, then high. Why: effort is a dial, and you pay for it in output tokens and in waiting time.
        r = providers.run(m, req.copy(effort=effort))
        # What: Ask the question at that effort level. Why: same question each time, so any difference comes from the model and the effort alone.
        rows.append({"Model": models.get(m).label, "Effort": effort, "Correct": evals.score(hard, r.text)["correct"],
                     "Output tokens": r.output_tokens, "Cost": models.usd(r.cost_usd), "Seconds": round(r.latency_s, 2),
                     "Answered by": r.provider})
        # What: Record: right or wrong, output tokens (thinking included), cost, seconds, and who answered. Why: the decision needs all of them: accuracy against cost and the customer's wait.
print("Question:", hard["question"])   # What: Print the question. Why: so you can judge the answers yourself.
pd.DataFrame(rows)
# What: Show the table. Why: if high effort doesn't change "Correct", it's cost and delay with no benefit for this job.'''),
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
# What: Load the tools that show a picture inside the notebook. Why: see what the customer sent before you judge how the model read it.
path = choose.statement_image("results/statement.png")
# What: Draw Asha's sample bank statement and save it as an image (invented data, for teaching). Why: a realistic screenshot, without using any real customer's details.
display(Image(path))
# What: Show it. Why: spot the two ₹1,200 PowerCo payments yourself, then check whether the model does.'''),
    code('''req = providers.Request(user="Here's my statement. Was I charged twice? Can you refund the duplicate?",
                        system=presets.POWERCO_SYSTEM, image=path,
                        documents=[("duplicate-payments", presets.ARTICLES["duplicate-payments"])])
# What: Build the request: Asha's message, PowerCo's instructions, the statement image and the duplicate-payments article. Why: this is what really arrives: words plus a screenshot, to be answered from PowerCo's own policy.
for m in ["haiku", "open"]:
    # What: Try a model that reads images (Haiku) and one that doesn't (the small open model). Why: it shows that "reads images" is a hard requirement for this job, not a nice-to-have.
    r = providers.run(m, req)
    # What: Send the request. Why: the same request to both, so the only difference is the model.
    print(f"--- {models.get(m).label} (images: {'yes' if models.get(m).images else 'no'}) · {r.input_tokens} tokens in")
    # What: Print the model's name, whether it reads images, and how many tokens went in. Why: the image is counted as tokens too, so it shows up on the bill.
    print(r.text)   # What: Print the answer. Why: read whether it actually used the statement, or answered without it.
    print("Notes:", "; ".join(r.notes), "\\n")
    # What: Print the notes on how the request was handled. Why: a model that couldn't use the image still answers confidently; the notes are how you find out.'''),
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
# What: The switch: download and run the small open model for real? Why: it's off by default because it needs a GPU and a 1 GB download.
if LOAD_OPEN_MODEL:
    # What: If the switch is on, load the model and test it. Why: running your own model is the "own" side of rent-or-own; this shows it working.
    print(providers.load_open_model())
    # What: Download and start the open model, and print what was loaded. Why: confirms it's really running here, on your own machine, before you read its score.
    rep = evals.run_set("open", system=presets.POWERCO_SYSTEM)
    # What: Ask it the same 69 questions. Why: the same test as the rented models, so the comparison is fair.
    print(f"Open model on the test set: {rep['accuracy']:.0%} correct")
    # What: Print its score. Why: compare it with the rented models' scores in Part B.
print(providers.mode())
# What: Print what is answering now: real models, the open model, or the offline demo. Why: always know what produced the numbers you're looking at.'''),
    md("""
When is running your own cheaper? A rented GPU costs the same per hour whether it answers 10 questions or
10,000; an API costs per question. So there's a **break-even volume**.

**✏️ Exercise 3.** Write `breakeven(api_cost_per_request, gpu_cost_per_hour, hours_per_day=24)`: requests a day
above which the GPU is cheaper (a GPU day's cost divided by the cost of one API request).
"""),
    code('''def breakeven(api_cost_per_request, gpu_cost_per_hour, hours_per_day=24):
    # What: Define the break-even: requests a day above which renting a GPU is cheaper than paying per request. Why: a GPU costs the same per hour whether busy or idle, while an API costs per request, so volume decides.
    return gpu_cost_per_hour * hours_per_day / api_cost_per_request
    # What: A GPU day's cost divided by one API request's cost. Why: below this many requests a day, the API is cheaper; above it, the GPU (before staff and upkeep).''',
         '''def breakeven(api_cost_per_request, gpu_cost_per_hour, hours_per_day=24):
    # What: Define the break-even: requests a day above which renting a GPU is cheaper than paying per request. Why: a GPU costs the same per hour whether busy or idle, while an API costs per request, so volume decides.
    # TODO: the GPU's cost for a day, divided by one API request's cost
    #   Why: this one number tells the business at what daily volume owning starts to pay.
    raise NotImplementedError'''),
    code('''breakeven = checks.check_breakeven(breakeven)
# What: Wrap your function in the checker. Why: a wrong break-even could push the business into buying GPUs it doesn't need.
gpu_per_hour = 1.20          # a rented mid-range GPU, roughly; check current prices
# What: A typical rental price for a mid-range GPU, in dollars an hour. Why: it's an assumption. Put in a real quote, because the answer moves with it.
for m in ["haiku", "sonnet", "opus"]:
    # What: Work out the break-even against each Claude model. Why: against a cheap model, owning almost never pays; against an expensive one, it can.
    per_request = models.get(m).price(400, 120)
    # What: Price one typical support ticket: 400 tokens in, 120 tokens out. Why: the API side of the comparison is the cost of one ticket.
    print(f"{models.get(m).label:40} ${per_request:.5f}/ticket -> the GPU wins above "
          f"{breakeven(per_request, gpu_per_hour):,.0f} tickets a day")
    # What: Print the cost per ticket and the daily ticket volume above which the GPU is cheaper. Why: compare that number with PowerCo's real daily volume to decide whether to rent or own.'''),
    md("""
Against a cheap closed model, running your own rarely pays on cost alone, and the sum leaves out the
engineers, the monitoring and the quality gap. Teams run open models for other reasons: data that may not leave
the building, no dependence on one provider, or customising the model (Lab 7).

### Free ways to experiment (22)
"""),
    code('''pd.DataFrame(choose.FREE_OPTIONS, columns=["Option", "Cost", "Catch"])
# What: Show the free ways to try models: what each costs, and the catch. Why: free tiers are fine for learning, but their terms (training on your data, low limits) rule out customer data.'''),
    md("""
Free tiers are for learning and prototypes. Before sending real customer messages, read the terms: some free
tiers may use your prompts to train models, and rate limits are low.

> **Takeaway (21, 22):** rent for the strongest models and no servers; run your own for control and privacy, at
> volume, or to customise. Free options are for learning, not for customer data.

### Break it: choosing by price alone
"""),
    code('''cheapest = shortlist(needs_images=True)[0]
# What: Take the cheapest model that reads images, chosen on price alone. Why: this is the tempting shortcut: the lowest price that meets the requirements, with no test.
by_price = next(r for r in reports if r["model"] == cheapest) if any(r["model"] == cheapest for r in reports) else None
# What: Find its report card from Part B, if it was tested. Why: we need its real score to see what the shortcut would cost.
print("Cheapest model that reads images:", models.get(cheapest).label)
# What: Print its name. Why: this is the model a price-only decision would have picked.
if by_price:   # What: If it was tested, show how it did. Why: no test result means no evidence either way.
    print(f"Its test score: {by_price['accuracy']:.0%}. Hard questions right: "
          f"{sum(x['correct'] for x in by_price['rows'] if x['hard'])}/{sum(x['hard'] for x in by_price['rows'])}")
    # What: Print its score and how many hard questions it got right. Why: hard questions (refunds, money, deadlines) are where cheap models slip, and they cost the most.
print("Cheapest that PASSES 75%:", (lambda p: models.get(p).label if p else "none")(cheapest_that_passes(reports, 0.75)))
# What: Print the cheapest model that actually passes a 75% mark. Why: price alone against price after a test. The tested pick is the one you can defend to the business.'''),
    # ---------------------------------------------------------------- F
    md("""
## Part F · In the playground

- **🏁 Test set** tab: pick models and a system prompt, run all 69 questions, and see which is the cheapest that
  passes your mark.
- **🆚 Compare A/B** tab: put two models (from two companies, if you have the keys) side by side on one question;
  add the statement image; set effort.

`docs/guides/lab01_for_managers.md` is a 15-minute guide for colleagues who don't code.
"""),
    md("## Quick check\n\nThree questions on this lab. Type your letters in the second cell; answers are explained there."),
    code('''from llmlab import quiz   # What: Load the quiz. Why: three quick questions show whether the main ideas stuck.
quiz.show(1)
# What: Show Lab 1's three questions. Why: answer them before reading on; recalling is what makes it stick.'''),
    code('''quiz.check(1, quiz.answers(1))
# What: Check the answers (here, the right ones) and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.''',
         '''quiz.check(1, "")      # your answers, e.g. "b a c"
# What: Check your answers and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.'''),
    code('''from llmlab import providers
# What: Load the model-calling helpers again. Why: so this cell also works if you run it on its own.
print(providers.spend_summary())      # what this notebook has cost so far
# What: Print what this notebook has spent on real API calls. Why: know what your experiments cost. A session budget also stops calls before they get expensive.'''),
    code('''from llmlab.playground import launch
# What: Load the playground: an app that does what this notebook did, with buttons instead of code. Why: colleagues who don't code can try the models and the test themselves.
app = launch()          # in Colab: a public link; elsewhere http://127.0.0.1:7860
# What: Start it. Why: share the link with your manager and agree the model choice together.
# To stop the app when you're done, run: app.close()'''),
    md("""
## Reflect

1. PowerCo also wants to sort 50,000 incoming emails a day into *billing / outage / meter / moving*. Would you
   use the same model as for replies? How would you decide?
2. Your test set has 69 questions, and the ranges in Part B were still wide. How many would you want before
   switching every customer to a cheaper model? Which kinds of question would you add?
3. Legal says customer messages must not leave the EU. Which parts of this lab's choice change?

**Next:** Lab 2 builds the prompt: system prompts, clear instructions, examples and steps, tested on this same
test set.
"""),
]
