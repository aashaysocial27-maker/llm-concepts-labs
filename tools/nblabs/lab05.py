"""Lab 5 · The model writes: temperature & top-p (19), structured outputs (20)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md

NAME = "05_model_writes"

CELLS = [
    md(f"""
# Lab 5 · The model writes

{colab_badge(NAME)}

**Time:** about 70 minutes · **Level:** intermediate · **Runs:** free; the open model and any key make it real

At every step the model scores every possible next token (Lab 4). This lab is about the last two decisions:
**which** token to pick from those scores (temperature and top-p decide how adventurous), and **what shape**
the whole answer takes: free text for Asha, or JSON that PowerCo's ticket system can read without a human.
"""),
    concept_header(5),
    md("""
| Part | You do | Concept | Time |
|---|---|---|---|
| A | Turn scores into probabilities with temperature | 19 Temperature | 20 min |
| B | Cut the unlikely tail with top-p; see variety change | 5 Top-p | 15 min |
| C | Ask for JSON in words, then with a schema; measure what breaks | 20 Structured outputs | 25 min |
| D | The same in the playground | both | 10 min |

Exercises are marked **✏️**. Each has a check: ✅ means done; ❌ gives a hint and uses a reference answer so
**Run all** always works. Solutions: `notebooks/solutions/`.
"""),
    md("## Setup"),
    code(SETUP),
    code('''import numpy as np, pandas as pd
# What: Load numpy for maths on lists of numbers, and pandas for tables. Why: choosing the next token is arithmetic on scores, best compared as tables.
from llmlab import sampling, providers, models, presets, keys, checks
# What: Load the course helpers: sampling tools, model calls, model cards, preset text, keys and checks. Why: they let you see how a model picks each word, without building one.

LOAD_OPEN_MODEL = False      # True (GPU recommended) to use the open model's real next-token scores
# What: The switch: use the real small open model's scores? Why: off by default because it needs a GPU; a toy model stands in without it.
if LOAD_OPEN_MODEL:
    # What: If the switch is on, load the open model and print what loaded. Why: real next-token scores show the same effects as the toy, from a real model.
    print(providers.load_open_model())'''),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · From scores to a choice

{concept_tag(19)}

After reading the text so far, the model gives every token in its vocabulary a score (a **logit**). Here are
the top candidates after a sentence from PowerCo's refund policy:
"""),
    code('''text = "Your bill is"
# What: The text so far. Why: the model scores every possible next token given what's already written.
cands, logits, source = sampling.next_logits(text, k=10)
# What: Get the 10 likeliest next tokens and their scores (logits), and where they came from. Why: these scores are what temperature and top-p work on.
print(f"Next-token scores from {source}:")
# What: Say which model gave the scores. Why: always know whether you're looking at a real model or a toy.
pd.DataFrame({"Candidate": cands, "Score (logit)": np.round(logits, 2)})
# What: Show the candidates and their scores. Why: the starting point before any setting changes them.'''),
    md("""
Scores become probabilities with a **softmax**. **Temperature** divides the scores first:
- **below 1** sharpens: the top token gets even more likely (steady, repetitive),
- **above 1** flattens: unlikely tokens get a real chance (varied, and eventually nonsense),
- **0** means *always take the top token* (no randomness at all).

**✏️ Exercise 1.** Write `apply_temperature(logits, T)`: `softmax(logits / T)`; for `T == 0`, probability 1 on
the highest score and 0 elsewhere. (Subtract the max before `np.exp`, so big scores don't overflow.)
"""),
    code('''def apply_temperature(logits, T):
    # What: Define temperature: turn scores into chances, sharper or flatter. Why: it's the setting that decides how steady or varied answers are, which matters for policy answers.
    logits = np.asarray(logits, dtype=float)
    # What: Make sure the scores are a numpy array of decimals. Why: so the maths below works on any list.
    if T <= 0:
        # What: Temperature 0 or below means: always pick the top token. Why: the most repeatable setting, used when every customer should get the same answer.
        p = np.zeros_like(logits)   # What: Start with zero chance for every token. Why: only one will get any.
        p[np.argmax(logits)] = 1.0   # What: Give the top-scoring token all the chance. Why: no randomness at all.
        return p   # What: Return those chances. Why: done for this case.
    z = logits / T
    # What: Otherwise divide the scores by the temperature. Why: below 1 spreads them apart (steadier); above 1 squeezes them together (more varied).
    e = np.exp(z - z.max())
    # What: Raise e to each score, after subtracting the largest. Why: subtracting the largest avoids numbers too big for the computer, without changing the result.
    return e / e.sum()
    # What: Divide by the total so the chances add up to 1 (a softmax). Why: chances must add to 100% before one can be picked.''',
         '''def apply_temperature(logits, T):
    # What: Define temperature: turn scores into chances, sharper or flatter. Why: it's the setting that decides how steady or varied answers are, which matters for policy answers.
    logits = np.asarray(logits, dtype=float)
    # What: Make sure the scores are a numpy array of decimals. Why: so the maths below works on any list.
    # TODO: T <= 0 -> all probability on np.argmax(logits)
    # TODO: otherwise softmax(logits / T)  (subtract the max before np.exp)
    #   Why: low temperature keeps policy answers consistent; high temperature adds variety and risk.
    raise NotImplementedError'''),
    code('''apply_temperature = checks.check_temperature(apply_temperature)
# What: Check your function. Why: the table below depends on it.
table = {"Candidate": cands}
# What: Start a table with the candidate tokens. Why: one column per temperature will go next to them.
for T in [0, 0.3, 1.0, 2.0]:
    # What: Try four temperatures, from 0 to 2. Why: see the chances move from certain to spread out.
    p = apply_temperature(logits, T)
    # What: Work out the chances at this temperature. Why: same scores, only the setting changes.
    table[f"T={T}"] = [f"{x:.0%}" for x in p]
    # What: Add them to the table as percentages. Why: percentages are easy to compare.
    print(f"T={T}: uncertainty {sampling.entropy_bits(p):.2f} bits")
    # What: Print how uncertain the choice is, in bits. Why: one number for how predictable the next word is.
pd.DataFrame(table)
# What: Show the table. Why: temperature doesn't add knowledge; it only changes how far down the list the model will go.'''),
    md("""
> **Takeaway (19), part 1:** temperature doesn't make a model smarter or more creative. It only changes how far
> down its own list of guesses it is willing to go.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · Top-p: cut off the long tail

{concept_tag(19)}

A vocabulary has 150,000 tokens; most are absurd next words, but at high temperature their tiny chances add up.
**Top-p** (nucleus sampling) keeps only the likeliest tokens whose probabilities add up to `p`, then picks
among them.

**✏️ Exercise 2.** Write `top_p_filter(probs, p)`: sort high to low; keep tokens until the running total
reaches `p` (always keep at least one); set the rest to 0 and renormalise so the kept ones sum to 1.
"""),
    code('''def top_p_filter(probs, p):
    # What: Define top-p: keep only the likeliest tokens that together reach a share p, and drop the rest. Why: it cuts off absurd words that high temperature would otherwise let in.
    probs = np.asarray(probs, dtype=float)
    # What: Make sure the chances are a numpy array. Why: so the maths works on any list.
    order = np.argsort(-probs, kind="stable")
    # What: Put the tokens in order, most likely first. Why: top-p keeps from the top down.
    cum = np.cumsum(probs[order])
    # What: Add up the chances in that order. Why: the running total says when we've reached p.
    n = int(np.searchsorted(cum, p - 1e-12) + 1)
    # What: Count how many tokens it takes to reach p, at least one. Why: these are the only ones allowed.
    out = np.zeros_like(probs)   # What: Start with zero chance for every token. Why: dropped tokens stay at zero.
    out[order[:n]] = probs[order[:n]]
    # What: Copy back the chances of the tokens we keep. Why: they keep their relative chances.
    return out / out.sum()
    # What: Divide by the total so the kept chances add up to 1. Why: chances must add to 100% before one is picked.''',
         '''def top_p_filter(probs, p):
    # What: Define top-p: keep only the likeliest tokens that together reach a share p, and drop the rest. Why: it cuts off absurd words that high temperature would otherwise let in.
    probs = np.asarray(probs, dtype=float)
    # What: Make sure the chances are a numpy array. Why: so the maths works on any list.
    order = np.argsort(-probs, kind="stable")     # indexes, most likely first
    # What: Put the tokens in order, most likely first. Why: top-p keeps from the top down.
    # TODO: running total np.cumsum(probs[order]); keep the first n that reach p (n >= 1)
    #   Why: cutting the unlikely tail lets you add variety without nonsense in a customer reply.
    # TODO: zero the others and divide by the sum
    raise NotImplementedError'''),
    code('''top_p_filter = checks.check_top_p(top_p_filter)   # What: Check your function. Why: the counts below depend on it.
p = apply_temperature(logits, 1.5)
# What: Get the chances at a high temperature, 1.5. Why: where the long tail of odd words becomes a real risk.
for top_p in [1.0, 0.9, 0.5]:
    # What: Try three top-p values: keep everything, 90%, and 50%. Why: see how many candidates survive each cut.
    kept = top_p_filter(p, top_p)   # What: Apply the cut. Why: same chances, different cut.
    print(f"top-p {top_p}: {int((kept > 0).sum())} of {len(p)} candidates can be picked")
    # What: Print how many candidates can still be picked. Why: fewer candidates means fewer strange words in the answer.'''),
    md("Now let the toy model write. Five runs each, different random seeds:"),
    code('''for T, top_p in [(0, 1.0), (0.7, 1.0), (1.5, 1.0), (1.5, 0.5)]:
    # What: Try four settings, from fully steady to very varied, and very varied with a cut. Why: see what each does to real text.
    runs = [sampling.generate("A refund", n_words=8, temperature=T, top_p=top_p, seed=s) for s in range(5)]
    # What: Let the toy model write 8 words, five times, with different random seeds. Why: repeated runs show how much answers change.
    print(f"\\nT={T}, top-p={top_p}: {sampling.distinct(runs):.0%} different")
    # What: Print the setting and how many of the five runs differ. Why: for support answers you usually want them nearly all the same.
    for r in runs[:3]:   # What: Show the first three runs. Why: read the variety yourself.
        print("   ", r)   # What: Print one run. Why: see whether it still makes sense.'''),
    md("""
### On real models

Settings differ by company, and this lab handles it for you:
- **Claude 5.5 models don't accept temperature or top-p**: they are tuned to choose well on their own (the
  request leaves them out and says so).
- **OpenAI's reasoning models** may reject temperature; the request is retried without it, with a note.
- **Gemini** and the **open model** accept both.
"""),
    code('''keys.need("gemini-flash")
# What: Make sure there's a key for Gemini Flash, or the offline demo stands in. Why: compare how real models from different companies respond to temperature.
for m in ["open", "gemini-flash", "haiku"]:
    # What: Try the open model, Gemini Flash and Claude Haiku. Why: each company handles these settings differently.
    for T in [0.2, 1.6]:   # What: At a low and a high temperature. Why: see whether the setting changes the answers.
        answers = [providers.run(m, providers.Request(user=presets.ASHA, system=presets.POWERCO_SYSTEM, temperature=T, seed=s,
                                                      documents=[("duplicate-payments", presets.ARTICLES["duplicate-payments"])])).text
                   for s in range(3)]
        # What: Ask Asha's question three times with different seeds. Why: repeated answers show how much they vary.
        print(f"{models.get(m).label:42} T={T}: {sampling.distinct(answers):.0%} different. e.g. {answers[-1][:90]}")
        # What: Print how many of the three differ, and part of one answer. Why: Claude 5.5 models ignore temperature; others vary more as it rises, which affects consistency.'''),
    md("""
Claude's answers still vary a little between runs: it samples at its own setting, you just can't change it.

**When to use what:** for support answers, extraction and anything checked against a policy, use low
temperature (or the model's default) and the same prompt every time: you want the same answer to the same
question. Higher temperature is for brainstorming and drafts, where variety is the point.

> **Takeaway (19):** temperature and top-p control randomness, not quality. Low for facts and data, higher for
> ideas, and test that the setting is even accepted by the model you use.
"""),
    # ---------------------------------------------------------------- C
    md(f"""
## Part C · Answers your code can read

{concept_tag(20)}

PowerCo wants every ticket sorted automatically: intent, urgency, whether a human must step in, and the
account ID. Code can only use that if the answer is **valid JSON with exactly the expected fields and values**.
The rules are written as a **JSON schema**:
"""),
    code('''import json   # What: Load the tool that reads and writes JSON. Why: JSON is the format other software can read.
print(json.dumps(sampling.TICKET_SCHEMA, indent=2))
# What: Print the ticket schema: the fields and allowed values every answer must have. Why: the ticket system only works if every answer has exactly this shape.'''),
    md("""
**Way 1: ask in words.** "Reply in JSON with intent, urgency, ...". Models usually comply, but not always in
exactly the shape you need: a code fence around it, a friendly sentence before it, `"High"` instead of
`"high"`, a forgotten field. Run all 30 tickets:
"""),
    code('''MODEL = "haiku"          # any model; you'll be asked for a key
# What: Choose the model for this part. Why: we keep it fixed, so differences come from how we ask.
keys.need(MODEL)
# What: Make sure there's a key for it. Why: the provider bills per call; the key never appears in the notebook.
words = sampling.extract(MODEL, use_schema=False)
# What: Classify all 30 tickets, asking for JSON in words only. Why: the easy way most teams start with.
print(f"json.loads works on {words['loads']:.0%} of replies; usable (valid against the schema): {words['valid']:.0%}")
# What: Print how many replies are valid JSON, and how many match the schema. Why: an answer software can't read is a ticket that doesn't get routed.
pd.DataFrame([{k: r[k] for k in ("ticket", "reply", "problems")} for r in words["rows"] if not r["valid"]][:8])
# What: Show up to 8 replies that failed, and why. Why: see the kinds of mistakes: extra text, wrong values, missing fields.'''),
    md("""
Teams then write code to clean replies up.

**✏️ Exercise 3.** Write `parse_json_reply(text)`: take the text from the first `{` to the last `}` and parse
it with `json.loads`; return `None` if there's no `{`...`}` or it isn't valid JSON.
"""),
    code('''def parse_json_reply(text):
    # What: Define a clean-up: take the text from the first "{" to the last "}" and read it as JSON. Why: teams often add code like this to rescue messy replies.
    start, end = text.find("{"), text.rfind("}")
    # What: Find the first "{" and the last "}". Why: the JSON is usually between them, with chatter around it.
    if start < 0 or end < start:
        # What: If there's no pair, give up with None. Why: better to say "couldn't read it" than to guess.
        return None
    try:   # What: Try to read the part between them as JSON. Why: it may still be broken inside.
        return json.loads(text[start:end + 1])   # What: Return what was read. Why: a ticket the system can use.
    except ValueError:
        return None   # What: If it isn't valid JSON, return None. Why: a clear failure is safer than a wrong ticket.''',
         '''def parse_json_reply(text):
    # What: Define a clean-up: take the text from the first "{" to the last "}" and read it as JSON. Why: teams often add code like this to rescue messy replies.
    # TODO: find the first "{" and the last "}"; json.loads what's between them (inclusive); None on failure
    #   Why: clean-up code rescues the wrapping, but it can't fix a wrong value inside.
    raise NotImplementedError'''),
    code('''parse_json_reply = checks.check_parse_json_reply(parse_json_reply)
# What: Check your function. Why: the clean-up is used on every reply below.
cleaned = sampling.extract(MODEL, use_schema=False, parse=parse_json_reply)
# What: Classify the tickets again, cleaning each reply. Why: measure what clean-up code actually rescues.
print(f"After cleaning: {cleaned['parsed']:.0%} parse, but only {cleaned['valid']:.0%} are valid against the schema")
# What: Print how many now parse, and how many match the schema. Why: parsing isn't enough; wrong values still break the ticket system.
pd.DataFrame([{k: r[k] for k in ("ticket", "reply", "problems")} for r in cleaned["rows"] if r["parsed"] and not r["valid"]])
# What: Show the replies that parse but still don't match the schema. Why: these are the ones clean-up can't fix.'''),
    md("""
Cleaning fixes the wrapping, not the content: a wrong value or a missing field still breaks the ticket system.

**Way 2: structured outputs.** Send the schema with the request. The provider then constrains the model so it
can only produce tokens that keep the answer valid (Lab 4's next-token choice, with invalid tokens removed). On
Claude it's `output_config.format`; OpenAI calls it `response_format`; Gemini `response_json_schema`. This
repo sends the right one for each.
"""),
    code('''schema = sampling.extract(MODEL, use_schema=True)
# What: Classify the tickets once more, sending the schema with the request (structured outputs). Why: the provider then only lets the model write answers that fit the schema.
rows = []   # What: Start an empty table. Why: one row per way of asking.
for label, rep in [("Asked in words", words), ("Words + cleaning code", cleaned), ("Schema (structured outputs)", schema)]:
    # What: Compare the three ways: words, words plus clean-up, and the schema. Why: choose the way that works every time.
    rows.append({"Way": label, "Valid against the schema": f"{rep['valid']:.0%}", "Intent right": f"{rep['intent']:.0%}",
                 "Urgency right": f"{rep['urgency']:.0%}", "Answered by": ", ".join(sorted({r["provider"] for r in rep["rows"]}))})
    # What: Record valid shape, intent right, urgency right, and who answered. Why: the schema fixes the shape; the content still has to be checked, as in Lab 1.
pd.DataFrame(rows)
# What: Show the table. Why: when code reads the answer, send a schema; then test the content separately.'''),
    md("""
A schema guarantees the **shape**, not the **truth**: every answer is valid JSON, but the intent can still be
wrong. Check the content separately, as you did with the test set in Lab 1 (and, for facts, in Lab 6).

> **Takeaway (20):** when code reads the answer, send a schema. You get valid JSON every time, with no clean-up
> code; then test whether the values are right.
"""),
    # ---------------------------------------------------------------- D
    md("""
## Part D · In the playground

The **🎲 Next token & JSON** tab shows the next-token probabilities for any text with temperature and top-p
sliders, lets the toy model write with your settings, and runs the 30 tickets in words or with a schema on any
model. The **🆚 Compare A/B** presets *Temperature* and *Structured output* put the two side by side.

`docs/guides/lab05_for_managers.md` is a 15-minute guide for colleagues who don't code.
"""),
    md("## Quick check\n\nThree questions on this lab. Type your letters in the second cell; answers are explained there."),
    code('''from llmlab import quiz   # What: Load the quiz. Why: three quick questions show whether the main ideas stuck.
quiz.show(5)
# What: Show Lab 5's three questions. Why: answer them before reading on; recalling is what makes it stick.'''),
    code('''quiz.check(5, quiz.answers(5))
# What: Check the answers (here, the right ones) and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.''',
         '''quiz.check(5, "")      # your answers, e.g. "b a c"
# What: Check your answers and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.'''),
    code('''from llmlab import providers
# What: Load the model-calling helpers again. Why: so this cell also works if you run it on its own.
print(providers.spend_summary())      # what this notebook has cost so far
# What: Print what this notebook has spent on real API calls. Why: know what your experiments cost; a session budget also stops calls before they get expensive.'''),
    code('''from llmlab.playground import launch
# What: Load the playground: an app that does what this notebook did, with buttons instead of code. Why: colleagues who don't code can try temperature and JSON answers themselves.
app = launch()   # What: Start it. Why: share the link with your team, so a decision can be agreed together.
# To stop the app when you're done, run: app.close()'''),
    md("""
## Reflect

1. Marketing wants "more creative" support replies. What do you change, and what do you test before shipping?
2. A schema made every answer valid JSON. What could still go wrong when PowerCo's system acts on it?
3. Which PowerCo jobs need structured outputs, and which are better as free text?

**Next:** Lab 6 checks whether the answer is *true*: hallucinations, and grounding every claim in a source.
"""),
]
