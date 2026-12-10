"""Lab 3 · Count & price it: tokenization (10), token estimation (11), context windows (12), token pricing (13)."""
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
| A | See tokens; train your own tokenizer | 10 Tokenization | 20 min |
| B | Estimate tokens before you send, and see where the rule breaks | 11 Token estimation | 15 min |
| C | Check a request fits; trim a long chat to fit | 12 Context window | 15 min |
| D | Price one answer, then a month | 13 Token pricing | 15 min |
| E | See it in the playground; share it | all four | 10 min |

Exercises are marked **✏️**. Each has a check: ✅ means done; ❌ gives a hint and uses a reference answer so
**Run all** always works. Solutions: `notebooks/solutions/`.
"""),
    md("## Setup"),
    code(SETUP),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · Tokens are word pieces

{concept_tag(10)}

A model never sees letters or words. A **tokenizer** cuts text into pieces from a fixed **vocabulary** and turns
each piece into a number (its ID). The model reads the numbers and writes numbers back.

Claude's tokenizer isn't public: Claude tells you *how many* tokens, never *which* pieces. To see pieces, we use the
tokenizer of a small **open model** (Qwen2.5, downloaded in Colab). With no network, you get the *PowerCo tiny BPE*:
a real tokenizer of the same kind, trained in a second on PowerCo's help articles.
"""),
    code('''from llmlab import models, tokens
# What: Load the model cards and the token tools. Why: tokens are what every model counts and charges for, so we start there.

tok = tokens.open_tokenizer()
# What: Load the small open model's tokenizer: the part that cuts text into tokens. Why: seeing the real pieces explains why some messages cost more than others.
print(tok)
# What: Print what it is. Why: different models cut text differently, so always know which tokenizer gave a count.
tokens.show("Hi, I was charged twice for my PowerCo bill on 2 Dec, two payments of ₹1,200.", tok)
# What: Show Asha's message cut into tokens, one box per token. Why: you pay per token, not per word; this is what the bill is counting.'''),
    md("""
Each box is one token; `·` is a space (most tokens *start* with one). Now try very different text. Watch the
**tokens per word**: it is what you pay for.
"""),
    code('''for name, text in tokens.SAMPLES.items():
    # What: Go through the sample texts: English, Hindi, emoji, IDs and more. Why: PowerCo's customers write in all of these, and each costs differently.
    n = tok.count(text)   # What: Count its tokens. Why: the token count is the cost.
    print(f"{name:28} {n:4} tokens  {len(text.split()):3} words  {n / len(text.split()):.1f} tokens per word")
    # What: Print tokens, words and tokens per word. Why: tokens per word is the price of a language; higher means every reply in it costs more.'''),
    code('''tokens.show(tokens.SAMPLES["Hindi"], tok)
# What: Show the Hindi sample cut into tokens. Why: see why Hindi text costs several times more than the same message in English.
tokens.show(tokens.SAMPLES["Emoji and slang"], tok)
# What: Show the emoji and slang sample cut into tokens. Why: emoji and slang break into many small pieces, which adds cost and can confuse the model.'''),
    md("""
`▒` means *part of one character*: tokenizers like this one work on bytes, and ₹, Hindi letters and emoji take
2-4 bytes each. Text the tokenizer saw rarely while it was made (other scripts, rare words, IDs) breaks into many
small pieces. **Same meaning, more tokens, higher price.**

### How a tokenizer is made: train your own

Tokenizers are *trained* with **BPE** (byte-pair encoding): start from single bytes, and keep merging the most
frequent neighbouring pair into a new token until the vocabulary is full. Train two on PowerCo's articles:
"""),
    code('''small = tokens.train_bpe(vocab_size=300)
# What: Train a tiny tokenizer with a vocabulary of 300 pieces. Why: building one yourself shows where tokens come from.
big = tokens.train_bpe(vocab_size=3000)
# What: Train another with 3,000 pieces. Why: compare: a bigger vocabulary means fewer tokens for the same text.
for t in (small, big):
    # What: Show the same sentence with each. Why: fewer tokens means lower cost and more room in the window, at the price of a bigger model.
    tokens.show("PowerCo reverses duplicate charges within 5 working days.", t)
    # What: Cut PowerCo's refund sentence into tokens. Why: same text, two tokenizers, so the difference is the vocabulary alone.'''),
    md("""
**✏️ Exercise 1.** Write `tokens_per_word(tok, texts)`: total tokens over all the texts divided by total words
(`len(text.split())`). Then compare the two vocabularies on PowerCo's support tickets.
"""),
    code('''def tokens_per_word(tok, texts) -> float:
    # What: Define tokens per word for a set of texts. Why: one number to compare tokenizers or languages on cost.
    total_tokens = sum(tok.count(t) for t in texts)
    # What: Count all the tokens in all the texts. Why: the numerator: what you'd pay for.
    total_words = sum(len(t.split()) for t in texts)
    # What: Count all the words. Why: the denominator: what a person would count.
    return total_tokens / total_words
    # What: Divide one by the other. Why: higher means each customer message costs more to read and answer.''',
         '''def tokens_per_word(tok, texts) -> float:
    # What: Define tokens per word for a set of texts. Why: one number to compare tokenizers or languages on cost.
    # TODO: total tokens over all texts (tok.count(text)) divided by total words (len(text.split()))
    #   Why: this is how you check what a language, or a change of tokenizer, does to the bill.
    raise NotImplementedError'''),
    code('''from llmlab import checks   # What: Load the course's checks. Why: they test your function before you rely on it.
tickets = [t for t in tokens.corpus() if len(t) < 200]       # short customer messages
# What: Take PowerCo's short customer messages. Why: real support tickets, not textbook sentences, decide the cost.
tokens_per_word = checks.check_tokens_per_word(tokens_per_word, small, big, tickets)
# What: Check your function, and compare the two vocabularies on those tickets. Why: shows how much the vocabulary size changes the cost of real traffic.'''),
    md("""
A bigger vocabulary gives fewer tokens for the same text, but every token needs its own row of numbers inside the
model, so the model gets bigger. Real models choose 30,000 to 250,000 tokens. Qwen2.5 has about 151,000, trained
on many languages, so it handles Hindi far better than a tokenizer trained on English help articles.

> **Takeaway (10):** you pay per token, and the same message can be 1.3 or 10 tokens per word depending on the
> language, the content and the model's tokenizer.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · Estimate before you send

{concept_tag(11)}

You often need a token count *before* calling a model: to check a limit, to budget, to decide what to cut.
The rule of thumb: **about 4 characters per token in English**. It is free and instant. How wrong is it?

**✏️ Exercise 2.** Write `estimate_error(text, tok)`: `(estimate - real) / real`, where the estimate is
`tokens.estimate(text)` and `real` is `tok.count(text)`. Negative means the estimate is too low.
"""),
    code('''def estimate_error(text, tok) -> float:
    # What: Define the error of the 4-characters-per-token rule for a text. Why: budgets are often built on that rule; you need to know when it's wrong.
    real = tok.count(text)   # What: Count the real tokens. Why: the true number to compare against.
    return (tokens.estimate(text) - real) / real
    # What: Return how far off the estimate is, as a share of the real count. Why: minus 50% means the budget only covers half the real cost.''',
         '''def estimate_error(text, tok) -> float:
    # What: Define the error of the 4-characters-per-token rule for a text. Why: budgets are often built on that rule; you need to know when it's wrong.
    # TODO: (tokens.estimate(text) - tok.count(text)) / tok.count(text)
    #   Why: an estimate that's too low makes a budget overspend; this measures by how much.
    raise NotImplementedError'''),
    code('''estimate_error = checks.check_estimate_error(estimate_error, tok)
# What: Check your function. Why: a wrong error figure would hide exactly the risk you're measuring.
for name, text in tokens.SAMPLES.items():
    # What: Go through the sample texts. Why: the rule works for some kinds of text and fails for others.
    print(f"{name:28} real {tok.count(text):4}  estimate {tokens.estimate(text):4}  error {estimate_error(text, tok):+.0%}")
    # What: Print the real count, the estimate and the error. Why: shows where a budget built on the rule would break: other scripts, emoji, IDs.'''),
    md("""
The rule works for plain English and fails badly for other scripts, emoji, IDs and code: the estimate is far too
low, so a budget built on it overspends. Fix it by **measuring**: count ASCII characters and other characters
separately, with ratios measured on your own text.

**✏️ Exercise 3.** Write `better_estimate(text, chars_per_token, tokens_per_other_char)`: ASCII characters
(`c.isascii()`) divided by `chars_per_token`, plus other characters times `tokens_per_other_char`, rounded up.
The next cell measures both ratios with your tokenizer.
"""),
    code('''import math   # What: Load maths helpers. Why: we need to round the estimate up.

def better_estimate(text, chars_per_token=4.0, tokens_per_other_char=1.0) -> int:
    # What: Define a better estimate: English characters and other characters counted separately, each with its own ratio. Why: one rule for all text underestimates Hindi and emoji badly; two measured ratios fix most of it.
    ascii_chars = sum(c.isascii() for c in text)
    # What: Count the plain English (ASCII) characters. Why: about four of these make one token.
    other = len(text) - ascii_chars
    # What: Count the rest: Hindi letters, ₹, emoji. Why: these can take a whole token or more each.
    return math.ceil(ascii_chars / chars_per_token + other * tokens_per_other_char)
    # What: Combine both with their ratios and round up. Why: rounding up keeps the budget on the safe side.''',
         '''import math   # What: Load maths helpers. Why: we need to round the estimate up.

def better_estimate(text, chars_per_token=4.0, tokens_per_other_char=1.0) -> int:
    # What: Define a better estimate: English characters and other characters counted separately, each with its own ratio. Why: one rule for all text underestimates Hindi and emoji badly; two measured ratios fix most of it.
    # TODO: count ASCII characters (c.isascii()) and the others; combine them with the two ratios; round up
    #   Why: separate ratios for English and other characters keep the budget right for PowerCo's Hindi-speaking
    #   customers too.
    raise NotImplementedError'''),
    code('''english = [t for t in tokens.corpus() if t.isascii()]
# What: Take the English-only messages. Why: to measure the English ratio on real text, not guess it.
chars_per_token = checks.ref_calibrate(tok, english)                       # measured, not guessed
# What: Measure characters per token on them. Why: measured from your own traffic beats a rule of thumb.
hindi = tokens.SAMPLES["Hindi"]   # What: Take the Hindi sample. Why: to measure the ratio for non-English characters.
tokens_per_other_char = tok.count(hindi) / sum(not c.isascii() for c in hindi)
# What: Measure tokens per Hindi character. Why: a separate measured ratio for the other scripts.
print(f"Measured: {chars_per_token:.2f} English characters per token, "
      f"{tokens_per_other_char:.2f} tokens per non-English character")
# What: Print both measured ratios. Why: these numbers go into the cost forecast.
better_estimate = checks.check_better_estimate(better_estimate, tok, chars_per_token, tokens_per_other_char)
# What: Check your estimator with the measured ratios. Why: confirms it stays close across languages before a budget depends on it.'''),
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
# What: Load the key helper. Why: exact counts come from each company's own service, which needs a key.
compare_models = ["haiku", "opus", "gpt-small", "gemini-flash", "grok-fast"]
# What: The models to compare, from four companies. Why: the same text costs a different number of tokens on each.
keys.need(*compare_models)
# What: Make sure there's a key for each, or skip the ones without. Why: exact counts need the provider; without a key you still see the estimate.

asha = tokens.SAMPLES["Asha's question (English)"]
# What: Take Asha's question in English. Why: one real message, counted everywhere.
for m in compare_models:   # What: Go through each model. Why: compare token counts across vendors.
    exact = tokens.exact_count(asha, m)
    # What: Ask the model's own tokenizer for the exact count. Why: billing uses the exact count, not an estimate.
    print(f"{models.get(m).label:34} exact: {exact if exact else 'no key / not available':>24}   "
          f"4-characters estimate: {tokens.estimate(asha)}")
    # What: Print the exact count and the 4-characters estimate side by side. Why: shows how far the estimate is from what you'll be billed.'''),
    code('''gpt_tok = tokens.openai_tokenizer()      # a closed model's real pieces (needs a one-time download)
# What: Load OpenAI's tokenizer, if it can be downloaded here. Why: see how a closed model cuts the same Hindi text.
if gpt_tok:
    # What: If it loaded, show the Hindi sample cut into its tokens. Why: different tokenizers price the same language very differently.
    tokens.show(tokens.SAMPLES["Hindi"], gpt_tok)
else:
    print("OpenAI's tokenizer couldn't be downloaded here; in Colab it can.")
    # What: Otherwise, say why it isn't shown. Why: a missing download shouldn't stop the notebook.'''),
    md("> **Takeaway (11):** estimate to plan, measure to decide. The 4-characters rule is English-only."),
    # ---------------------------------------------------------------- C
    md(f"""
## Part C · Will it fit?

{concept_tag(12)}

The **context window** is the most tokens one request can hold: the prompt *and* the answer. Claude Opus 5.5 holds
1,000,000; the small open model 32,768. A request that doesn't fit is refused, or (in some tools) silently cut.
"""),
    code('''from llmlab import models   # What: Load the model cards. Why: each card lists the window size and the longest answer.
for key in ["haiku", "opus", "open"]:
    # What: Look at three models: small, large and the open one. Why: their windows differ a lot.
    m = models.get(key)   # What: Get the model's card. Why: the card holds the limits.
    print(f"{m.label:45} window {m.context_window:>9,}   longest answer {m.max_output:>7,}")
    # What: Print the context window and the longest answer it allows. Why: a request that doesn't fit is refused or cut, so these are hard limits.'''),
    md("**✏️ Exercise 4.** Write `fits(model_key, prompt_tokens, max_output)`: `True` if the prompt and the longest "
       "answer you allow both fit in the model's window."),
    code('''def fits(model_key, prompt_tokens, max_output) -> bool:
    # What: Define a check: do the prompt and the longest answer fit in the model's window? Why: catch requests that would fail before you send them and pay.
    return prompt_tokens + max_output <= models.get(model_key).context_window
    # What: Add the two and compare with the window. Why: the window must hold both what the model reads and what it writes.''',
         '''def fits(model_key, prompt_tokens, max_output) -> bool:
    # What: Define a check: do the prompt and the longest answer fit in the model's window? Why: catch requests that would fail before you send them and pay.
    # TODO: use models.get(model_key).context_window
    #   Why: a request that doesn't fit fails, or loses text without warning, so check before sending.
    raise NotImplementedError'''),
    code('''fits = checks.check_fits(fits)   # What: Check your function. Why: it will guard real requests, so it must be right.
manual = "\\n\\n".join(t for t in tokens.corpus()) * 40        # the whole help centre, 40 times: a long manual
# What: Build a very long manual: the whole help centre, repeated 40 times. Why: simulates stuffing a huge document into one prompt.
n = tok.count(manual)   # What: Count its tokens. Why: the size decides which models can take it.
for key in ["haiku", "open"]:
    # What: Check it against the small window and the big one. Why: shows which models could take the whole manual in one request.
    print(f"{key:6} {n:,} prompt tokens + 1,000 answer: fits = {fits(key, n, 1_000)}")
    # What: Print whether it fits. Why: if it doesn't fit, you need retrieval (the RAG track) or a bigger window.'''),
    md("""
A long chat grows with every turn. When it no longer fits, a common fix is to keep the system prompt and drop the
oldest turns.

**✏️ Exercise 5.** Write `trim_history(messages, budget, count)`: always keep `messages[0]` (the system prompt);
then add the newest messages, going backwards, while the total `count(...)` stays within `budget`. Return them in
the original order.
"""),
    code('''def trim_history(messages, budget, count):
    # What: Define trimming: keep the system prompt, then as many of the newest messages as fit the budget. Why: long chats outgrow the window; trimming keeps them going within cost.
    first, kept, used = messages[0], [], count(messages[0])
    # What: Keep the first message (the system prompt) and count its tokens. Why: the instructions must never be dropped.
    for m in reversed(messages[1:]):
        # What: Walk backwards from the newest message. Why: the latest turns matter most to the current question.
        if used + count(m) > budget:   # What: Stop when the next message wouldn't fit. Why: never go over the budget.
            break
        kept.append(m)   # What: Keep this message. Why: it fits, so the model can still see it.
        used += count(m)   # What: Add its tokens to the total used. Why: track what's left of the budget.
    return [first] + kept[::-1]
    # What: Return the system prompt plus the kept messages, back in time order. Why: the model needs the conversation in the right order.''',
         '''def trim_history(messages, budget, count):
    # What: Define trimming: keep the system prompt, then as many of the newest messages as fit the budget. Why: long chats outgrow the window; trimming keeps them going within cost.
    # TODO: keep messages[0]; walk backwards from the newest message while it fits; return in order
    #   Why: this keeps long chats within the window and the budget without losing the instructions.
    raise NotImplementedError'''),
    code('''trim_history = checks.check_trim_history(trim_history)
# What: Check your function. Why: wrong trimming could drop the system prompt, and with it the rules.
chat = ["System: you are PowerCo's assistant."] + [f"Turn {i}: " + tokens.SAMPLES["A help article"] for i in range(1, 60)]
# What: Build a long chat: a system prompt and 59 turns. Why: a conversation that's grown too long.
kept = trim_history(chat, budget=2_000, count=tok.count)
# What: Trim it to 2,000 tokens. Why: a fixed budget per request keeps cost predictable.
print(f"{len(chat)} messages, {sum(map(tok.count, chat)):,} tokens -> kept {len(kept)}, "
      f"{sum(map(tok.count, kept)):,} tokens: the system prompt and turns {kept[1][:8]}...{kept[-1][:8]}")
# What: Print how many messages and tokens were kept, and which turns. Why: see exactly what the model would forget, like an account number from turn 1.'''),
    md("""
Dropping old turns can drop what matters: if Asha gave her account number in turn 1, it's gone. Better tools
summarise old turns or keep pinned facts.

> **Takeaway (12):** the window holds the prompt *and* the answer. Big windows are convenient, not free: every
> token in them is paid for, on every request.
"""),
    # ---------------------------------------------------------------- D
    md(f"""
## Part D · What it costs

{concept_tag(13)}

You pay per **million tokens**, with separate prices for input (what the model reads) and output (what it writes).
Output costs **5×** input on every Claude model here. Claude Haiku 5.5 also charges more when the prompt is over
100,000 tokens.
"""),
    code('''import pandas as pd   # What: Load pandas for tables. Why: prices are easiest to compare in a table.
pd.DataFrame([(m.label, m.price_in, m.price_out, m.long_prompt_price) for m in models.MODELS.values()],
             columns=["Model", "$ / M input", "$ / M output", "Over-100K price (threshold, in, out)"])
# What: Show every model's input and output price, and its higher price for very long prompts. Why: output costs several times input, and some models charge more above a length, so both matter.'''),
    md("**✏️ Exercise 6.** Write `cost(model_key, input_tokens, output_tokens)` in dollars. Use the card's "
       "`price_in`/`price_out`, and its `long_prompt_price` when the prompt is over the threshold."),
    code('''def cost(model_key, input_tokens, output_tokens) -> float:
    # What: Define the cost in dollars of one request. Why: every budget and business case starts from this sum.
    card = models.get(model_key)   # What: Get the model's card. Why: the card holds the prices.
    p_in, p_out = card.price_in, card.price_out
    # What: Start with the normal input and output prices. Why: most requests pay these.
    if card.long_prompt_price and input_tokens > card.long_prompt_price[0]:
        # What: If the prompt is over the long-prompt threshold, switch to the higher prices. Why: very long prompts cost more per token on some models.
        _, p_in, p_out = card.long_prompt_price
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000
    # What: Tokens times price per million, for input and output. Why: this is how the provider's bill is worked out.''',
         '''def cost(model_key, input_tokens, output_tokens) -> float:
    # What: Define the cost in dollars of one request. Why: every budget and business case starts from this sum.
    card = models.get(model_key)   # What: Get the model's card. Why: the card holds the prices.
    # TODO: (input_tokens * price_in + output_tokens * price_out) / 1_000_000
    #   Why: this one sum turns token counts into the number the business plans around.
    #       and use card.long_prompt_price = (threshold, price_in, price_out) above the threshold
    raise NotImplementedError'''),
    code('''cost = checks.check_cost(cost)
# What: Check your cost function on known cases. Why: a wrong price would mislead every budget built on it.'''),
    md("""
Now price Asha's ticket the way a manager sees it. A PowerCo reply reads the system prompt, the policy article
and her message (about 400 tokens) and writes about 120. PowerCo gets **10,000 such tickets a day**.
"""),
    code('''prompt_in, answer_out, per_day = 400, 120, 10_000
# What: A typical ticket: 400 tokens in, 120 out, 10,000 tickets a day. Why: these are PowerCo's real volumes, so the result is a real budget.
rows = []   # What: Start an empty table. Why: one row per model.
for key in ["haiku", "sonnet", "opus"]:
    # What: Price it on three Claude models. Why: compare the monthly bill for small, medium and large.
    c = cost(key, prompt_in, answer_out)   # What: Work out the cost of one ticket. Why: the unit price.
    rows.append((models.get(key).label, f"${c:.5f}", f"${c * per_day:,.2f}", f"${c * per_day * 30:,.0f}"))
    # What: Add a row: per ticket, per day and per 30 days. Why: managers decide on monthly totals, not fractions of a cent.
pd.DataFrame(rows, columns=["Model", "Per ticket", "Per day", "Per 30 days"])
# What: Show the table. Why: the gap between models is clearest at a month's volume.'''),
    md("""
**Break it.** Two common mistakes, priced:
1. *"Just put the whole help centre in every prompt."* (no retrieval; all ~13 articles every time)
2. *"Let it explain itself fully."* (answers of 600 tokens instead of 120)
"""),
    code('''help_centre = sum(tok.count(t) for t in tokens.corpus())
# What: Count the tokens in the whole help centre. Why: the cost of putting every article in every prompt.
for label, tin, tout in [("Baseline", prompt_in, answer_out),
                         ("Whole help centre in every prompt", prompt_in + help_centre, answer_out),
                         ("Long answers", prompt_in, 600)]:
    # What: Three set-ups: the baseline, the whole help centre in every prompt, and long answers. Why: two common mistakes, priced.
    month = cost("sonnet", tin, tout) * per_day * 30
    # What: Work out 30 days' cost on Sonnet. Why: a month's bill makes the mistakes visible.
    print(f"{label:36} {tin:6,} in {tout:4} out   Sonnet, 30 days: ${month:,.0f}")
    # What: Print tokens in, tokens out and the month's cost. Why: shows which shortcut costs most, and why retrieval and short answers pay.'''),
    md("""
Longer answers cost more than longer prompts, token for token, because output costs 5× input. And (preview of
Lab 4) a repeated prompt start can be **cached** and read at a tenth of the price.

> **Takeaway (13):** cost = tokens in × input price + tokens out × output price, times volume. Know which side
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
    code('''from llmlab import quiz   # What: Load the quiz. Why: three quick questions show whether the main ideas stuck.
quiz.show(3)
# What: Show Lab 3's three questions. Why: answer them before reading on; recalling is what makes it stick.'''),
    code('''quiz.check(3, quiz.answers(3))
# What: Check the answers (here, the right ones) and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.''',
         '''quiz.check(3, "")      # your answers, e.g. "b a c"
# What: Check your answers and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.'''),
    code('''from llmlab import providers
# What: Load the model-calling helpers again. Why: so this cell also works if you run it on its own.
print(providers.spend_summary())      # what this notebook has cost so far
# What: Print what this notebook has spent on real API calls. Why: know what your experiments cost; a session budget also stops calls before they get expensive.'''),
    code('''from llmlab.playground import launch
# What: Load the playground: an app that does what this notebook did, with buttons instead of code. Why: colleagues who don't code can try tokens and prices themselves.
app = launch()          # in Colab: a public link; elsewhere http://127.0.0.1:7860
# What: Start it. Why: share the link with your team, so a decision can be agreed together.
# To stop the app when you're done, run: app.close() (it also stops when the runtime ends)'''),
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
