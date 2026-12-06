"""Lab 3 · Count & price it: tokenization (1), token estimation (13), context windows (4), token pricing (12)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md

NAME = "03_count_and_price"

CELLS = [
    md(f"""
# Lab 3 · Count & price it

{colab_badge(NAME)}

**Time:** about 75 minutes · **Level:** beginner to intermediate · **Runs:** free, with no key and no GPU

Asha writes to PowerCo: *"I was charged twice for my bill on 2 Dec, two payments of ₹1,200. Can you refund the
duplicate?"* Before any model reads that, it is cut into **tokens**. Tokens decide what the request costs, whether
it fits, and how fast the answer comes. In this lab you see tokens, count them, estimate them, check they fit,
and price them, for one message and for 10,000 a day.
"""),
    concept_header(3),
    md("""
| Part | You do | Concept | Time |
|---|---|---|---|
| A | See tokens; train your own tokenizer | 1 Tokenization | 20 min |
| B | Estimate tokens before you send, and see where the rule breaks | 13 Token estimation | 15 min |
| C | Check a request fits; trim a long chat to fit | 4 Context window | 15 min |
| D | Price one answer, then a month | 12 Token pricing | 15 min |
| E | See it in the playground; share it | all four | 10 min |

Exercises are marked **✏️**. Each has a check: ✅ means done; ❌ gives a hint and uses a reference answer so
**Run all** always works. Solutions: `notebooks/solutions/`.
"""),
    md("## Setup"),
    code(SETUP),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · Tokens are word pieces

{concept_tag(1)}

A model never sees letters or words. A **tokenizer** cuts text into pieces from a fixed **vocabulary** and turns
each piece into a number (its ID). The model reads the numbers and writes numbers back.

Claude's tokenizer isn't public: Claude tells you *how many* tokens, never *which* pieces. To see pieces, we use the
tokenizer of a small **open model** (Qwen2.5, downloaded in Colab). With no network, you get the *PowerCo tiny BPE*:
a real tokenizer of the same kind, trained in a second on PowerCo's help articles.
"""),
    code('''from llmlab import models, tokens

tok = tokens.open_tokenizer()
print(tok)
tokens.show("Hi, I was charged twice for my PowerCo bill on 2 Dec, two payments of ₹1,200.", tok)'''),
    md("""
Each box is one token; `·` is a space (most tokens *start* with one). Now try very different text. Watch the
**tokens per word**: it is what you pay for.
"""),
    code('''for name, text in tokens.SAMPLES.items():
    n = tok.count(text)
    print(f"{name:28} {n:4} tokens  {len(text.split()):3} words  {n / len(text.split()):.1f} tokens per word")'''),
    code('''tokens.show(tokens.SAMPLES["Hindi"], tok)
tokens.show(tokens.SAMPLES["Emoji and slang"], tok)'''),
    md("""
`▒` means *part of one character*: tokenizers like this one work on bytes, and ₹, Hindi letters and emoji take
2-4 bytes each. Text the tokenizer saw rarely while it was made (other scripts, rare words, IDs) breaks into many
small pieces. **Same meaning, more tokens, higher price.**

### How a tokenizer is made: train your own

Tokenizers are *trained* with **BPE** (byte-pair encoding): start from single bytes, and keep merging the most
frequent neighbouring pair into a new token until the vocabulary is full. Train two on PowerCo's articles:
"""),
    code('''small = tokens.train_bpe(vocab_size=300)
big = tokens.train_bpe(vocab_size=3000)
for t in (small, big):
    tokens.show("PowerCo reverses duplicate charges within 5 working days.", t)'''),
    md("""
**✏️ Exercise 1.** Write `tokens_per_word(tok, texts)`: total tokens over all the texts divided by total words
(`len(text.split())`). Then compare the two vocabularies on PowerCo's support tickets.
"""),
    code('''def tokens_per_word(tok, texts) -> float:
    total_tokens = sum(tok.count(t) for t in texts)
    total_words = sum(len(t.split()) for t in texts)
    return total_tokens / total_words''',
         '''def tokens_per_word(tok, texts) -> float:
    # TODO: total tokens over all texts (tok.count(text)) divided by total words (len(text.split()))
    raise NotImplementedError'''),
    code('''from llmlab import checks
tickets = [t for t in tokens.corpus() if len(t) < 200]       # short customer messages
tokens_per_word = checks.check_tokens_per_word(tokens_per_word, small, big, tickets)'''),
    md("""
A bigger vocabulary gives fewer tokens for the same text, but every token needs its own row of numbers inside the
model, so the model gets bigger. Real models choose 30,000 to 250,000 tokens. Qwen2.5 has about 151,000, trained
on many languages, so it handles Hindi far better than a tokenizer trained on English help articles.

> **Takeaway (1):** you pay per token, and the same message can be 1.3 or 10 tokens per word depending on the
> language, the content and the model's tokenizer.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · Estimate before you send

{concept_tag(13)}

You often need a token count *before* calling a model: to check a limit, to budget, to decide what to cut.
The rule of thumb: **about 4 characters per token in English**. It is free and instant. How wrong is it?

**✏️ Exercise 2.** Write `estimate_error(text, tok)`: `(estimate - real) / real`, where the estimate is
`tokens.estimate(text)` and `real` is `tok.count(text)`. Negative means the estimate is too low.
"""),
    code('''def estimate_error(text, tok) -> float:
    real = tok.count(text)
    return (tokens.estimate(text) - real) / real''',
         '''def estimate_error(text, tok) -> float:
    # TODO: (tokens.estimate(text) - tok.count(text)) / tok.count(text)
    raise NotImplementedError'''),
    code('''estimate_error = checks.check_estimate_error(estimate_error, tok)
for name, text in tokens.SAMPLES.items():
    print(f"{name:28} real {tok.count(text):4}  estimate {tokens.estimate(text):4}  error {estimate_error(text, tok):+.0%}")'''),
    md("""
The rule works for plain English and fails badly for other scripts, emoji, IDs and code: the estimate is far too
low, so a budget built on it overspends. Fix it by **measuring**: count ASCII characters and other characters
separately, with ratios measured on your own text.

**✏️ Exercise 3.** Write `better_estimate(text, chars_per_token, tokens_per_other_char)`: ASCII characters
(`c.isascii()`) divided by `chars_per_token`, plus other characters times `tokens_per_other_char`, rounded up.
The next cell measures both ratios with your tokenizer.
"""),
    code('''import math

def better_estimate(text, chars_per_token=4.0, tokens_per_other_char=1.0) -> int:
    ascii_chars = sum(c.isascii() for c in text)
    other = len(text) - ascii_chars
    return math.ceil(ascii_chars / chars_per_token + other * tokens_per_other_char)''',
         '''import math

def better_estimate(text, chars_per_token=4.0, tokens_per_other_char=1.0) -> int:
    # TODO: count ASCII characters (c.isascii()) and the others; combine them with the two ratios; round up
    raise NotImplementedError'''),
    code('''english = [t for t in tokens.corpus() if t.isascii()]
chars_per_token = checks.ref_calibrate(tok, english)                       # measured, not guessed
hindi = tokens.SAMPLES["Hindi"]
tokens_per_other_char = tok.count(hindi) / sum(not c.isascii() for c in hindi)
print(f"Measured: {chars_per_token:.2f} English characters per token, "
      f"{tokens_per_other_char:.2f} tokens per non-English character")
better_estimate = checks.check_better_estimate(better_estimate, tok, chars_per_token, tokens_per_other_char)'''),
    md("""
### The models' own counts

Estimates are for planning. For the exact number, ask the model's own tokenizer. Different companies' models
cut the same text differently, so **the same text has a different count on every model** (Claude Haiku 5.5's
tokenizer, for example, counts about 30% more tokens than Claude Haiku 4.5's).

- **OpenAI**'s tokenizer is public: it counts here, with no key, and you can even see its pieces.
- **Claude, Gemini and Grok** count through their APIs (free calls), so they need a key.

The next cell asks for any key you don't have yet (hidden input; press Enter to skip that company).
"""),
    code('''from llmlab import keys
compare_models = ["haiku", "opus", "gpt-small", "gemini-flash", "grok-fast"]
keys.need(*compare_models)

asha = tokens.SAMPLES["Asha's question (English)"]
for m in compare_models:
    exact = tokens.exact_count(asha, m)
    print(f"{models.get(m).label:34} exact: {exact if exact else 'no key / not available':>24}   "
          f"4-characters estimate: {tokens.estimate(asha)}")'''),
    code('''gpt_tok = tokens.openai_tokenizer()      # a closed model's real pieces (needs a one-time download)
if gpt_tok:
    tokens.show(tokens.SAMPLES["Hindi"], gpt_tok)
else:
    print("OpenAI's tokenizer couldn't be downloaded here; in Colab it can.")'''),
    md("> **Takeaway (13):** estimate to plan, measure to decide. The 4-characters rule is English-only."),
    # ---------------------------------------------------------------- C
    md(f"""
## Part C · Will it fit?

{concept_tag(4)}

The **context window** is the most tokens one request can hold: the prompt *and* the answer. Claude Opus 5.5 holds
1,000,000; the small open model 32,768. A request that doesn't fit is refused, or (in some tools) silently cut.
"""),
    code('''from llmlab import models
for key in ["haiku", "opus", "open"]:
    m = models.get(key)
    print(f"{m.label:45} window {m.context_window:>9,}   longest answer {m.max_output:>7,}")'''),
    md("**✏️ Exercise 4.** Write `fits(model_key, prompt_tokens, max_output)`: `True` if the prompt and the longest "
       "answer you allow both fit in the model's window."),
    code('''def fits(model_key, prompt_tokens, max_output) -> bool:
    return prompt_tokens + max_output <= models.get(model_key).context_window''',
         '''def fits(model_key, prompt_tokens, max_output) -> bool:
    # TODO: use models.get(model_key).context_window
    raise NotImplementedError'''),
    code('''fits = checks.check_fits(fits)
manual = "\\n\\n".join(t for t in tokens.corpus()) * 40        # the whole help centre, 40 times: a long manual
n = tok.count(manual)
for key in ["haiku", "open"]:
    print(f"{key:6} {n:,} prompt tokens + 1,000 answer: fits = {fits(key, n, 1_000)}")'''),
    md("""
A long chat grows with every turn. When it no longer fits, a common fix is to keep the system prompt and drop the
oldest turns.

**✏️ Exercise 5.** Write `trim_history(messages, budget, count)`: always keep `messages[0]` (the system prompt);
then add the newest messages, going backwards, while the total `count(...)` stays within `budget`. Return them in
the original order.
"""),
    code('''def trim_history(messages, budget, count):
    first, kept, used = messages[0], [], count(messages[0])
    for m in reversed(messages[1:]):
        if used + count(m) > budget:
            break
        kept.append(m)
        used += count(m)
    return [first] + kept[::-1]''',
         '''def trim_history(messages, budget, count):
    # TODO: keep messages[0]; walk backwards from the newest message while it fits; return in order
    raise NotImplementedError'''),
    code('''trim_history = checks.check_trim_history(trim_history)
chat = ["System: you are PowerCo's assistant."] + [f"Turn {i}: " + tokens.SAMPLES["A help article"] for i in range(1, 60)]
kept = trim_history(chat, budget=2_000, count=tok.count)
print(f"{len(chat)} messages, {sum(map(tok.count, chat)):,} tokens -> kept {len(kept)}, "
      f"{sum(map(tok.count, kept)):,} tokens: the system prompt and turns {kept[1][:8]}...{kept[-1][:8]}")'''),
    md("""
Dropping old turns can drop what matters: if Asha gave her account number in turn 1, it's gone. Better tools
summarise old turns or keep pinned facts.

> **Takeaway (4):** the window holds the prompt *and* the answer. Big windows are convenient, not free: every
> token in them is paid for, on every request.
"""),
    # ---------------------------------------------------------------- D
    md(f"""
## Part D · What it costs

{concept_tag(12)}

You pay per **million tokens**, with separate prices for input (what the model reads) and output (what it writes).
Output costs **5×** input on every Claude model here. Claude Haiku 5.5 also charges more when the prompt is over
100,000 tokens.
"""),
    code('''import pandas as pd
pd.DataFrame([(m.label, m.price_in, m.price_out, m.long_prompt_price) for m in models.MODELS.values()],
             columns=["Model", "$ / M input", "$ / M output", "Over-100K price (threshold, in, out)"])'''),
    md("**✏️ Exercise 6.** Write `cost(model_key, input_tokens, output_tokens)` in dollars. Use the card's "
       "`price_in`/`price_out`, and its `long_prompt_price` when the prompt is over the threshold."),
    code('''def cost(model_key, input_tokens, output_tokens) -> float:
    card = models.get(model_key)
    p_in, p_out = card.price_in, card.price_out
    if card.long_prompt_price and input_tokens > card.long_prompt_price[0]:
        _, p_in, p_out = card.long_prompt_price
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000''',
         '''def cost(model_key, input_tokens, output_tokens) -> float:
    card = models.get(model_key)
    # TODO: (input_tokens * price_in + output_tokens * price_out) / 1_000_000
    #       and use card.long_prompt_price = (threshold, price_in, price_out) above the threshold
    raise NotImplementedError'''),
    code('''cost = checks.check_cost(cost)'''),
    md("""
Now price Asha's ticket the way a manager sees it. A PowerCo reply reads the system prompt, the policy article
and her message (about 400 tokens) and writes about 120. PowerCo gets **10,000 such tickets a day**.
"""),
    code('''prompt_in, answer_out, per_day = 400, 120, 10_000
rows = []
for key in ["haiku", "sonnet", "opus"]:
    c = cost(key, prompt_in, answer_out)
    rows.append((models.get(key).label, f"${c:.5f}", f"${c * per_day:,.2f}", f"${c * per_day * 30:,.0f}"))
pd.DataFrame(rows, columns=["Model", "Per ticket", "Per day", "Per 30 days"])'''),
    md("""
**Break it.** Two common mistakes, priced:
1. *"Just put the whole help centre in every prompt."* (no retrieval; all ~13 articles every time)
2. *"Let it explain itself fully."* (answers of 600 tokens instead of 120)
"""),
    code('''help_centre = sum(tok.count(t) for t in tokens.corpus())
for label, tin, tout in [("Baseline", prompt_in, answer_out),
                         ("Whole help centre in every prompt", prompt_in + help_centre, answer_out),
                         ("Long answers", prompt_in, 600)]:
    month = cost("sonnet", tin, tout) * per_day * 30
    print(f"{label:36} {tin:6,} in {tout:4} out   Sonnet, 30 days: ${month:,.0f}")'''),
    md("""
Longer answers cost more than longer prompts, token for token, because output costs 5× input. And (preview of
Lab 4) a repeated prompt start can be **cached** and read at a tenth of the price.

> **Takeaway (12):** cost = tokens in × input price + tokens out × output price, times volume. Know which side
> your money goes to before you optimise.
"""),
    # ---------------------------------------------------------------- E
    md("""
## Part E · See it in the playground

Everything in this lab is on the **🔤 Tokens & cost** tab of the playground: type or paste any text and see its
tokens, real counts against the estimate, the price on every model and how much of each window it fills. The
**🆚 Compare A/B** tab shows how switching the model or changing the prompt changes tokens, price and speed.

In Colab the next cell prints a **public link**: send it to a manager or a product owner, no code needed
(`docs/guides/lab03_for_managers.md` is a 15-minute guide for them). Choose **Manager view** at the top to hide
token IDs and engineering settings.
"""),
    md("## Quick check\n\nThree questions on this lab. Type your letters in the second cell; answers are explained there."),
    code('''from llmlab import quiz
quiz.show(3)'''),
    code('''quiz.check(3, quiz.answers(3))''',
         '''quiz.check(3, "")      # your answers, e.g. "b a c"'''),
    code('''from llmlab import providers
print(providers.spend_summary())      # what this notebook has cost so far'''),
    code('''from llmlab.playground import launch
app = launch()          # in Colab: a public link; elsewhere http://127.0.0.1:7860
# app.close()           # stops it (it also stops when the runtime ends)'''),
    md("""
**Try in the playground (5 minutes):**
1. Pick the *Hindi* sample, then *Emoji and slang*: how far off is the 4-characters estimate?
2. Choose *A help article* and drag **Paste it this many times** to 3,000. Which model stops fitting first?
   When does Claude Haiku's price per answer jump, and why?
3. Set **Answer length** to 2,000 tokens: what happens to the monthly cost?
4. Choose **Train your own tiny BPE** and move the vocabulary size from 260 to 5,000. Watch the token count.

## Reflect

1. Your support team writes to customers in English and Hindi. How should that change your cost estimate?
2. A colleague says "the context window is 1M tokens, so let's send everything every time". What do you answer?
3. Which costs more for PowerCo: a 200-token longer prompt, or a 200-token longer answer? By how much?

**Next:** Lab 4 opens the model up: transformers, attention, the KV cache, and the prompt caching that makes a
repeated prompt start cheaper.
"""),
]
