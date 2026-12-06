"""Lab 5 · The model writes: temperature & top-p (5), structured outputs (9)."""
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
| A | Turn scores into probabilities with temperature | 5 Temperature | 20 min |
| B | Cut the unlikely tail with top-p; see variety change | 5 Top-p | 15 min |
| C | Ask for JSON in words, then with a schema; measure what breaks | 9 Structured outputs | 25 min |
| D | The same in the playground | both | 10 min |

Exercises are marked **✏️**. Each has a check: ✅ means done; ❌ gives a hint and uses a reference answer so
**Run all** always works. Solutions: `notebooks/solutions/`.
"""),
    md("## Setup"),
    code(SETUP),
    code('''import numpy as np, pandas as pd
from llmlab import sampling, providers, models, presets, keys, checks

LOAD_OPEN_MODEL = False      # True (GPU recommended) to use the open model's real next-token scores
if LOAD_OPEN_MODEL:
    print(providers.load_open_model())'''),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · From scores to a choice

{concept_tag(5)}

After reading the text so far, the model gives every token in its vocabulary a score (a **logit**). Here are
the top candidates after a sentence from PowerCo's refund policy:
"""),
    code('''text = "Your bill is"
cands, logits, source = sampling.next_logits(text, k=10)
print(f"Next-token scores from {source}:")
pd.DataFrame({"Candidate": cands, "Score (logit)": np.round(logits, 2)})'''),
    md("""
Scores become probabilities with a **softmax**. **Temperature** divides the scores first:
- **below 1** sharpens: the top token gets even more likely (steady, repetitive),
- **above 1** flattens: unlikely tokens get a real chance (varied, and eventually nonsense),
- **0** means *always take the top token* (no randomness at all).

**✏️ Exercise 1.** Write `apply_temperature(logits, T)`: `softmax(logits / T)`; for `T == 0`, probability 1 on
the highest score and 0 elsewhere. (Subtract the max before `np.exp`, so big scores don't overflow.)
"""),
    code('''def apply_temperature(logits, T):
    logits = np.asarray(logits, dtype=float)
    if T <= 0:
        p = np.zeros_like(logits)
        p[np.argmax(logits)] = 1.0
        return p
    z = logits / T
    e = np.exp(z - z.max())
    return e / e.sum()''',
         '''def apply_temperature(logits, T):
    logits = np.asarray(logits, dtype=float)
    # TODO: T <= 0 -> all probability on np.argmax(logits)
    # TODO: otherwise softmax(logits / T)  (subtract the max before np.exp)
    raise NotImplementedError'''),
    code('''apply_temperature = checks.check_temperature(apply_temperature)
table = {"Candidate": cands}
for T in [0, 0.3, 1.0, 2.0]:
    p = apply_temperature(logits, T)
    table[f"T={T}"] = [f"{x:.0%}" for x in p]
    print(f"T={T}: uncertainty {sampling.entropy_bits(p):.2f} bits")
pd.DataFrame(table)'''),
    md("""
> **Takeaway (5), part 1:** temperature doesn't make a model smarter or more creative. It only changes how far
> down its own list of guesses it is willing to go.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · Top-p: cut off the long tail

{concept_tag(5)}

A vocabulary has 150,000 tokens; most are absurd next words, but at high temperature their tiny chances add up.
**Top-p** (nucleus sampling) keeps only the likeliest tokens whose probabilities add up to `p`, then picks
among them.

**✏️ Exercise 2.** Write `top_p_filter(probs, p)`: sort high to low; keep tokens until the running total
reaches `p` (always keep at least one); set the rest to 0 and renormalise so the kept ones sum to 1.
"""),
    code('''def top_p_filter(probs, p):
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(-probs, kind="stable")
    cum = np.cumsum(probs[order])
    n = int(np.searchsorted(cum, p - 1e-12) + 1)
    out = np.zeros_like(probs)
    out[order[:n]] = probs[order[:n]]
    return out / out.sum()''',
         '''def top_p_filter(probs, p):
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(-probs, kind="stable")     # indexes, most likely first
    # TODO: running total np.cumsum(probs[order]); keep the first n that reach p (n >= 1)
    # TODO: zero the others and divide by the sum
    raise NotImplementedError'''),
    code('''top_p_filter = checks.check_top_p(top_p_filter)
p = apply_temperature(logits, 1.5)
for top_p in [1.0, 0.9, 0.5]:
    kept = top_p_filter(p, top_p)
    print(f"top-p {top_p}: {int((kept > 0).sum())} of {len(p)} candidates can be picked")'''),
    md("Now let the toy model write. Five runs each, different random seeds:"),
    code('''for T, top_p in [(0, 1.0), (0.7, 1.0), (1.5, 1.0), (1.5, 0.5)]:
    runs = [sampling.generate("A refund", n_words=8, temperature=T, top_p=top_p, seed=s) for s in range(5)]
    print(f"\\nT={T}, top-p={top_p}: {sampling.distinct(runs):.0%} different")
    for r in runs[:3]:
        print("   ", r)'''),
    md("""
### On real models

Settings differ by company, and this lab handles it for you:
- **Claude 5.5 models don't accept temperature or top-p**: they are tuned to choose well on their own (the
  request leaves them out and says so).
- **OpenAI's reasoning models** may reject temperature; the request is retried without it, with a note.
- **Gemini** and the **open model** accept both.
"""),
    code('''keys.need("gemini-flash")
for m in ["open", "gemini-flash", "haiku"]:
    for T in [0.2, 1.6]:
        answers = [providers.run(m, providers.Request(user=presets.ASHA, system=presets.POWERCO_SYSTEM, temperature=T, seed=s,
                                                      documents=[("duplicate-payments", presets.ARTICLES["duplicate-payments"])])).text
                   for s in range(3)]
        print(f"{models.get(m).label:42} T={T}: {sampling.distinct(answers):.0%} different. e.g. {answers[-1][:90]}")'''),
    md("""
Claude's answers still vary a little between runs: it samples at its own setting, you just can't change it.

**When to use what:** for support answers, extraction and anything checked against a policy, use low
temperature (or the model's default) and the same prompt every time: you want the same answer to the same
question. Higher temperature is for brainstorming and drafts, where variety is the point.

> **Takeaway (5):** temperature and top-p control randomness, not quality. Low for facts and data, higher for
> ideas, and test that the setting is even accepted by the model you use.
"""),
    # ---------------------------------------------------------------- C
    md(f"""
## Part C · Answers your code can read

{concept_tag(9)}

PowerCo wants every ticket sorted automatically: intent, urgency, whether a human must step in, and the
account ID. Code can only use that if the answer is **valid JSON with exactly the expected fields and values**.
The rules are written as a **JSON schema**:
"""),
    code('''import json
print(json.dumps(sampling.TICKET_SCHEMA, indent=2))'''),
    md("""
**Way 1: ask in words.** "Reply in JSON with intent, urgency, ...". Models usually comply, but not always in
exactly the shape you need: a code fence around it, a friendly sentence before it, `"High"` instead of
`"high"`, a forgotten field. Run all 30 tickets:
"""),
    code('''MODEL = "haiku"          # any model; you'll be asked for a key
keys.need(MODEL)
words = sampling.extract(MODEL, use_schema=False)
print(f"json.loads works on {words['loads']:.0%} of replies; usable (valid against the schema): {words['valid']:.0%}")
pd.DataFrame([{k: r[k] for k in ("ticket", "reply", "problems")} for r in words["rows"] if not r["valid"]][:8])'''),
    md("""
Teams then write code to clean replies up.

**✏️ Exercise 3.** Write `parse_json_reply(text)`: take the text from the first `{` to the last `}` and parse
it with `json.loads`; return `None` if there's no `{`...`}` or it isn't valid JSON.
"""),
    code('''def parse_json_reply(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except ValueError:
        return None''',
         '''def parse_json_reply(text):
    # TODO: find the first "{" and the last "}"; json.loads what's between them (inclusive); None on failure
    raise NotImplementedError'''),
    code('''parse_json_reply = checks.check_parse_json_reply(parse_json_reply)
cleaned = sampling.extract(MODEL, use_schema=False, parse=parse_json_reply)
print(f"After cleaning: {cleaned['parsed']:.0%} parse, but only {cleaned['valid']:.0%} are valid against the schema")
pd.DataFrame([{k: r[k] for k in ("ticket", "reply", "problems")} for r in cleaned["rows"] if r["parsed"] and not r["valid"]])'''),
    md("""
Cleaning fixes the wrapping, not the content: a wrong value or a missing field still breaks the ticket system.

**Way 2: structured outputs.** Send the schema with the request. The provider then constrains the model so it
can only produce tokens that keep the answer valid (Lab 4's next-token choice, with invalid tokens removed). On
Claude it's `output_config.format`; OpenAI calls it `response_format`; Gemini `response_json_schema`. This
repo sends the right one for each.
"""),
    code('''schema = sampling.extract(MODEL, use_schema=True)
rows = []
for label, rep in [("Asked in words", words), ("Words + cleaning code", cleaned), ("Schema (structured outputs)", schema)]:
    rows.append({"Way": label, "Valid against the schema": f"{rep['valid']:.0%}", "Intent right": f"{rep['intent']:.0%}",
                 "Urgency right": f"{rep['urgency']:.0%}", "Answered by": ", ".join(sorted({r["provider"] for r in rep["rows"]}))})
pd.DataFrame(rows)'''),
    md("""
A schema guarantees the **shape**, not the **truth**: every answer is valid JSON, but the intent can still be
wrong. Check the content separately, as you did with the test set in Lab 1 (and, for facts, in Lab 6).

> **Takeaway (9):** when code reads the answer, send a schema. You get valid JSON every time, with no clean-up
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
    code('''from llmlab import quiz
quiz.show(5)'''),
    code('''quiz.check(5, quiz.answers(5))''',
         '''quiz.check(5, "")      # your answers, e.g. "b a c"'''),
    code('''from llmlab import providers
print(providers.spend_summary())      # what this notebook has cost so far'''),
    code('''from llmlab.playground import launch
app = launch()
# app.close()'''),
    md("""
## Reflect

1. Marketing wants "more creative" support replies. What do you change, and what do you test before shipping?
2. A schema made every answer valid JSON. What could still go wrong when PowerCo's system acts on it?
3. Which PowerCo jobs need structured outputs, and which are better as free text?

**Next:** Lab 6 checks whether the answer is *true*: hallucinations, and grounding every claim in a source.
"""),
]
