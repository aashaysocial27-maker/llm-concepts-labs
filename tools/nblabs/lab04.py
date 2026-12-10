"""Lab 4 · The model reads it: transformer (14), self-attention (15), KV cache (16), prompt caching (17),
cache-friendly order (18)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md

NAME = "04_model_reads_it"

CELLS = [
    md(f"""
# Lab 4 · The model reads it

{colab_badge(NAME)}

**Time:** about 80 minutes · **Level:** intermediate · **Runs:** free (numpy); the open model shows real attention

Asha's message is now tokens (Lab 3). What does the model *do* with them? This lab opens it up just enough to
explain three things you pay for: why long prompts are slow, why writing gets slower as the answer grows
(and how the **KV cache** fixes it), and why sending the same prompt start again can cost **a tenth** as much
(**prompt caching**), if you put things in the right order.
"""),
    concept_header(4),
    md("""
| Part | You do | Concept | Time |
|---|---|---|---|
| A | See a transformer write one token at a time | 14 Transformer | 10 min |
| B | Write self-attention in numpy; see what Asha's words look at | 15 Self-attention | 25 min |
| C | Generate with and without the KV cache; size the cache | 16 KV cache | 15 min |
| D | Cache the prompt start; order the prompt so the cache hits | 10, 11 | 25 min |
| E | The same in the playground | all five | 5 min |

Exercises are marked **✏️**. Each has a check: ✅ means done; ❌ gives a hint and uses a reference answer so
**Run all** always works. Solutions: `notebooks/solutions/`.
"""),
    md("## Setup"),
    code(SETUP),
    code('''import numpy as np, pandas as pd
# What: Load numpy for maths on arrays of numbers, and pandas for tables. Why: attention is arithmetic on grids of numbers, and the results are easiest to compare as tables.
from IPython.display import HTML, display
# What: Load the tools that show coloured HTML in the notebook. Why: attention is easiest to understand as colours over words.
from llmlab import inside, models, providers, presets, tokens, keys, checks
# What: Load the course helpers: model internals, model cards, model calls, preset text, tokens, keys and checks. Why: they let you look inside a model without building one from scratch.

LOAD_OPEN_MODEL = False      # True (GPU recommended) to see the real model's attention and next-token guesses
# What: The switch: load the real small open model? Why: off by default, because it needs a GPU; without it a tiny teaching model stands in.
if LOAD_OPEN_MODEL:
    # What: If the switch is on, load the open model and print what loaded. Why: real attention patterns from a real model are more convincing than a toy.
    print(providers.load_open_model())'''),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · One token at a time

{concept_tag(14)}

A **transformer** is a stack of identical layers. Each layer lets every token look at the earlier tokens
(**attention**, Part B) and then think about what it saw (a small neural network). After the last layer, the
model scores every token in its vocabulary as the possible *next* token. It picks one, adds it to the text,
and runs again. A 120-token answer is 120 runs.

Here is a tiny transformer in numpy (random weights, so its "words" are just numbers). It is small, but every
part is real: embeddings, causal attention, a feed-forward network, a next-token head.
"""),
    code('''tiny = inside.TinyDecoder(vocab=200, d=64, layers=2)
# What: Build a tiny transformer: 200 possible tokens, 64 numbers per token, 2 layers. Why: small enough to run anywhere, with the same moving parts as a real model.
prompt = [5, 17, 42, 8]   # What: A short prompt, given as token IDs. Why: models see numbers, not words.
ids, work, secs = tiny.generate(prompt, new_tokens=8)
# What: Generate 8 new tokens, one at a time, and record the work done and the time taken. Why: writing one token at a time is why answers stream, and why output is slower and pricier than input.
print("Prompt:", prompt, "→ generated:", ids[len(prompt):])
# What: Print the prompt and the new tokens. Why: see that each new token is added to the end, then the model goes again.
print(f"{len(tiny.L)} layers × {tiny.d} numbers per token; next-token scores over {tiny.vocab} tokens")
# What: Print its size: layers, numbers per token, and how many tokens it chooses from. Why: real models are the same shape, just thousands of times bigger, which is what you pay for.'''),
    md("""
Two facts follow from "one token at a time", and you will price both:
- **Reading** the prompt can be done for all tokens at once (fast, in parallel).
- **Writing** is one token after another. Output is slower than input, and (Lab 3) costs about 5× as much.

> **Takeaway (14):** a transformer reads all the tokens it has, scores every possible next token, picks one,
> and repeats. Everything else in this lab is about not doing that work twice.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · Attention: which earlier words matter?

{concept_tag(15)}

In each layer, each token asks a question (its **query**), every earlier token offers a label (its **key**),
and the match decides how much of that token's content (its **value**) to take. In numbers:

`weights = softmax(Q · Kᵀ / √d)` with later tokens masked out, then `output = weights · V`.

**✏️ Exercise 1.** Write `attention(Q, K, V, causal=True)` returning `(output, weights)`. Use `inside.softmax`.
For the **causal mask**, set the scores above the diagonal to `-np.inf` before the softmax, so a token can't
look at tokens after it.
"""),
    code('''def attention(Q, K, V, causal=True):
    # What: Define attention: each token decides how much to use from each earlier token. Why: it's how the model connects "refund" to "duplicate" in the same message, the core of understanding it.
    d = Q.shape[-1]
    # What: Get the size of each query vector. Why: used to scale the scores so they don't grow with model size.
    scores = Q @ K.T / np.sqrt(d)
    # What: Score every pair of tokens: how well each question (query) matches each label (key). Why: a high score means that earlier token matters for this one.
    if causal:
        # What: If causal, stop tokens from looking ahead. Why: when writing, the model can't see words it hasn't written yet.
        n = scores.shape[0]   # What: Count the tokens. Why: the mask is a square, one row and column per token.
        scores = np.where(np.tril(np.ones((n, n), dtype=bool)), scores, -np.inf)
        # What: Set every score above the diagonal (the future) to minus infinity. Why: after the next step, those become exactly zero attention.
    weights = inside.softmax(scores, axis=-1)
    # What: Turn each row of scores into weights that add up to 1 (softmax). Why: each token shares out its attention like a budget.
    return weights @ V, weights
    # What: Mix the values by those weights, and return the result and the weights. Why: each token ends up carrying the information it paid most attention to.''',
         '''def attention(Q, K, V, causal=True):
    # What: Define attention: each token decides how much to use from each earlier token. Why: it's how the model connects "refund" to "duplicate" in the same message, the core of understanding it.
    d = Q.shape[-1]
    # What: Get the size of each query vector. Why: used to scale the scores so they don't grow with model size.
    # TODO: scores = Q @ K.T / sqrt(d)
    # TODO: if causal, scores above the diagonal -> -np.inf  (hint: np.tril(np.ones((n, n), dtype=bool)))
    # TODO: weights = inside.softmax(scores, axis=-1); return weights @ V, weights
    #   Why: attention is how the model links the words that matter; its cost grows with the square of the prompt's
    #   length.
    raise NotImplementedError'''),
    code('''attention = checks.check_attention(attention)
# What: Check your function on known cases. Why: everything else in this part uses it.
Q = K = V = np.eye(4)
# What: Use four simple vectors for queries, keys and values. Why: a small, clean case where you can predict the answer.
out, w = attention(Q, K, V)   # What: Run attention on them. Why: see the mask at work.
print(np.round(w, 2))
# What: Print the weights, rounded. Why: each row sums to 1, and the zeros above the diagonal are the mask.'''),
    md("""
Each row sums to 1; the zeros above the diagonal are the mask. Now Asha's message. With the open model loaded
you see its **real** attention (last layer, averaged over heads); without it, a toy whose word vectors were
learned from PowerCo's help articles.
"""),
    code('''pieces, w, source = inside.attention_for(presets.ASHA)
# What: Work out attention for Asha's message, from the real model if loaded, otherwise from the toy. Why: see which of her words the model connects.
print("Attention from", source)
# What: Say where the attention came from. Why: always know whether you're looking at a real model or a teaching toy.
display(HTML(inside.attention_html(pieces, w)))
# What: Show her message coloured by attention. Why: a picture of what the model "reads together".
for word in ["refund", "duplicate"]:
    # What: Look at two key words: refund and duplicate. Why: these decide what she wants and what PowerCo should do.
    i = next((k for k, p in enumerate(pieces) if word in p.lower()), None)
    # What: Find where the word appears in her message. Why: the model works on pieces, so we search for the piece that contains it.
    if i is not None:
        # What: If found, print the four pieces it looks at most. Why: shows whether the model links the refund to the right payment.
        print(f"'{pieces[i].strip()}' looks most at:", ", ".join(f"{p.strip()} ({x:.2f})" for p, x in inside.top_links(pieces, w, i, 4)))'''),
    md("""
Every token attends to every earlier token, so the work grows with the **square** of the length: a prompt
twice as long takes about four times the attention work. That is one reason long prompts are slow, and why
"just send everything" (Lab 3) costs time as well as money.

> **Takeaway (15):** attention lets each token pull in what it needs from earlier tokens. It's what makes
> models understand context, and its cost grows quickly with length.
"""),
    # ---------------------------------------------------------------- C
    md(f"""
## Part C · The KV cache: don't re-read what you've read

{concept_tag(16)}

To write token 101, the model needs every earlier token's key and value, in every layer. Those don't change
once computed. The **KV cache** keeps them, so each step only computes the new token. Same answer, less work.
"""),
    code('''prompt = [i % 200 for i in range(1, 300)]
# What: A long prompt of 299 tokens. Why: the longer the prompt, the bigger the saving from the cache.
a = tiny.generate(prompt, 100, use_cache=True)
# What: Generate 100 tokens with the KV cache. Why: the cache keeps earlier tokens' keys and values, so they aren't recomputed.
b = tiny.generate(prompt, 100, use_cache=False)
# What: Generate the same 100 tokens without it. Why: to compare the work and the time.
print("Same tokens with and without the cache:", a[0] == b[0])
# What: Print whether both gave the same tokens. Why: the cache saves work without changing the answer.
print(f"With the cache:    {a[1]:>8,} token-layer computations, {a[2]:.3f} s")
# What: Print the work and time with the cache. Why: the fast path every real model uses.
print(f"Without the cache: {b[1]:>8,} token-layer computations, {b[2]:.3f} s  ({b[2] / a[2]:.0f}× slower)")
# What: Print the work and time without it, and how many times slower. Why: shows why answers would be far slower, and costlier to serve, without it.'''),
    md("""
**✏️ Exercise 2.** Count the work per layer. Without the cache, step `t` (from 0) re-reads `prompt_len + t`
tokens. With it, the prompt is read once, then each further step computes one token (the last token's output is
never needed: `prompt_len + new_tokens - 1`, and never negative).
"""),
    code('''def work_without_cache(prompt_len, new_tokens):
    # What: Define the work without a cache: each step re-reads the prompt plus everything written so far. Why: this is what makes long answers slow if nothing is reused.
    return sum(prompt_len + t for t in range(new_tokens))
    # What: Add up the tokens read at every step. Why: the total grows fast with the length of the answer.

def work_with_cache(prompt_len, new_tokens):
    # What: Define the work with a cache: read the prompt once, then one new token per step. Why: the cache turns a growing cost into a steady one.
    return prompt_len + max(new_tokens - 1, 0)
    # What: The prompt, plus one per new token after the first. Why: the last token's output is never needed, so it's not counted.''',
         '''def work_without_cache(prompt_len, new_tokens):
    # What: Define the work without a cache: each step re-reads the prompt plus everything written so far. Why: this is what makes long answers slow if nothing is reused.
    # TODO: sum of (prompt_len + t) for t = 0 .. new_tokens - 1
    #   Why: this is the work a provider pays for in GPUs, and it shows up in your price and waiting time.
    raise NotImplementedError

def work_with_cache(prompt_len, new_tokens):
    # What: Define the work with a cache: read the prompt once, then one new token per step. Why: the cache turns a growing cost into a steady one.
    # TODO: prompt_len + max(new_tokens - 1, 0)
    #   Why: the cache makes each new token cost about the same, however long the conversation.
    raise NotImplementedError'''),
    code('''work_without_cache, work_with_cache = checks.check_kv_work(work_without_cache, work_with_cache)
# What: Check both functions on known cases. Why: the comparison below depends on them.
for p, n in [(400, 120), (20_000, 500), (200_000, 2_000)]:
    # What: Try three sizes: a support ticket, a long document, and a very long one. Why: the saving grows with the length of the prompt.
    print(f"{p:>8,} prompt + {n:>5,} answer: {work_without_cache(p, n) / work_with_cache(p, n):>6,.0f}× less work with the cache")
    # What: Print how many times less work the cache needs. Why: shows why long prompts would be unaffordable without it.'''),
    md("""
The cache isn't free: it uses **memory**, two vectors per token per layer, for every conversation being
answered at once. That memory, not compute, often limits how many customers one GPU can serve.
"""),
    code('''for n in [1_000, 32_768]:
    # What: Try a short conversation and the longest the small model allows. Why: memory grows with every token kept.
    mb = inside.kv_cache_bytes(**inside.QWEN_05B, tokens_=n) / 1e6
    # What: Work out the KV cache's memory for that many tokens, in megabytes. Why: memory per conversation decides how many customers one GPU can serve at once.
    print(f"Qwen2.5 0.5B, {n:>6,} tokens: {mb:,.0f} MB of KV cache per conversation (16-bit numbers)")
    # What: Print it. Why: this, not compute, is often what limits capacity and drives the hosting bill.'''),
    md("""
Every API model already uses a KV cache inside each answer: you don't switch it on. It explains why answers
stream token by token at a steady speed, and why long conversations need big GPUs.

> **Takeaway (16):** inside one answer, the model keeps earlier tokens' keys and values instead of recomputing
> them. Less work, more memory.
"""),
    # ---------------------------------------------------------------- D
    md(f"""
## Part D · Prompt caching: re-use the start, across requests

{concept_tag(17, 18)}

The KV cache lives inside one answer. **Prompt caching** keeps the work on a prompt's *start* between requests.
If PowerCo sends the same system prompt and help articles with every question, the provider can store their
processed form and re-use it: those tokens then cost about **a tenth** of the input price and are read faster.

The rules (Claude; others are similar):
- The cached part must be **exactly** the same, from the very first token. One changed character early on, and
  nothing after it can be re-used.
- It must be long enough: at least 512 tokens on Claude 5.5 models (1,024 on OpenAI).
- An entry lives 5 minutes after it was last used. Writing it costs 1.25× the input price on Claude; reading it
  about 0.1×. OpenAI and Gemini cache automatically with no write fee.

Send the same long start twice. With a key you see the provider's real numbers; without one, the offline demo
simulates them:
"""),
    code('''keys.need("haiku")
# What: Make sure there's a key for Haiku, or the offline demo stands in. Why: prompt caching is a real provider feature, best seen with real calls.
articles = list(presets.ARTICLES.items())
# What: Take all the help articles. Why: a long, unchanging start for every request, which is exactly what caching saves.
rows = []   # What: Start an empty table. Why: one row per request.
for i, q in enumerate(["When is my bill due?", "How much is the late fee?", "Can I get a paper bill?"]):
    # What: Ask three different questions in a row. Why: different questions, same start, as real customers do.
    r = providers.run("haiku", providers.Request(user=q, system=presets.POWERCO_SYSTEM, documents=articles, cache=True))
    # What: Send each with the same instructions and articles, asking the provider to cache the start. Why: the first request writes the cache and the next ones read it at a fraction of the price.
    rows.append({"Request": i + 1, "Question": q, "Input tokens": r.input_tokens, "Read from cache": r.cached_tokens,
                 "Written to cache": r.cache_write_tokens, "Cost": models.usd(r.cost_usd),
                 "Seconds": round(r.latency_s, 2), "Answered by": r.provider})
    # What: Record tokens in, tokens read from and written to the cache, cost, time and who answered. Why: shows the saving on the bill, request by request.
pd.DataFrame(rows)   # What: Show the table. Why: compare the first request with the later ones.'''),
    md("""
The first request **writes** the cache (a little more expensive); the next ones **read** it. Now the catch:
the cache only works if the start is the same every time. Here are the parts of a PowerCo request, as a first
draft might order them:
"""),
    code('''blocks = inside.powerco_blocks()
# What: Get the parts of a PowerCo request, in a first draft's order. Why: the order decides whether anything can be cached.
pd.DataFrame([{"Part": n, "Changes": c, "Tokens": tokens.open_tokenizer().count(t), "Starts with": t[:60]}
              for n, t, c in blocks])
# What: Show each part, how often it changes, its size in tokens, and how it starts. Why: parts that change often must go last, or they break the cache for everything after them.'''),
    md("""
The date and time come first, and they change every request: so the start is never the same, and nothing is
ever cached.

**✏️ Exercise 3.** Write `cache_friendly(blocks)`: sort the parts so those that never change come first and
those that change every request come last. Use `inside.STABILITY[changes]` as the sort key (Python's `sorted`
keeps parts with the same key in their original order).
"""),
    code('''def cache_friendly(blocks):
    # What: Define a cache-friendly order: parts that never change first, those that change every request last. Why: the cache only reuses a start that's identical, so the stable parts must come first.
    return sorted(blocks, key=lambda b: inside.STABILITY[b[2]])
    # What: Sort the parts by how often they change. Why: this one change can cut the bill without touching the answer.''',
         '''def cache_friendly(blocks):
    # What: Define a cache-friendly order: parts that never change first, those that change every request last. Why: the cache only reuses a start that's identical, so the stable parts must come first.
    # TODO: sorted(...) by inside.STABILITY of each block's third item
    #   Why: a wrong order silently stops all caching and raises every request's cost.
    raise NotImplementedError'''),
    code('''cache_friendly = checks.check_cache_friendly(cache_friendly)
# What: Check your function. Why: a wrong order would quietly waste the cache.
print(" → ".join(n for n, _, _ in cache_friendly(blocks)))
# What: Print the new order. Why: this is the order to write into the system's design.'''),
    md("Now simulate a busy morning: 200 questions, one every 30 seconds, from 200 different customers."),
    code('''rows = []   # What: Start an empty table. Why: one row per order and model.
for order in inside.ORDERS:
    # What: Try each ordering: the first draft, the cache-friendly one, and one with the customer's name added at the top. Why: shows the saving, and how one small "personal" touch can destroy it.
    for m in ["haiku", "sonnet"]:   # What: On two models. Why: the saving in dollars depends on the model's price.
        s = inside.simulate(inside.scenario(order), n_requests=200, gap_s=30, model_key=m)
        # What: Simulate a busy morning: 200 questions, one every 30 seconds. Why: real traffic decides how often the cache is still warm.
        rows.append({"Order": order, "Model": models.get(m).label, "Cached start (tokens)": s["cacheable_tokens"],
                     "Hit rate": f"{s['hit_rate']:.0%}", "Cost": models.usd(s["cost"]),
                     "Without caching": models.usd(s["no_cache_cost"]), "Saving": f"{s['saving']:.0%}"})
        # What: Record the cached start, the hit rate, the cost with and without caching, and the saving. Why: the numbers to take to the business.
pd.DataFrame(rows)
# What: Show the table. Why: the name-at-the-top row is the costly mistake, and nothing errors to warn you.'''),
    md("""
The third row is the **silent invalidator**: someone "personalised" the system prompt with the customer's name.
The prompt *looks* stable, but its first lines now differ for every customer, so the cache never hits again,
and nothing errors. On Claude it's worse than no caching at all: every request pays the 1.25× write fee for an
entry nobody reads. Personal details belong at the end, next to the message.

**Break it yourself:** change `gap_s` to 400 (one question every 6–7 minutes). What happens to the hit rate,
and why?

> **Takeaway (17, 18):** a repeated prompt start can be read at about a tenth of the price. Put what never
> changes first and what changes last, keep the start byte-for-byte identical, and check the cached-token count
> in the usage numbers, because a broken cache fails silently.
"""),
    # ---------------------------------------------------------------- E
    md("""
## Part E · In the playground

The **🧠 Inside & caching** tab shows attention for any text you type, the KV cache's work and memory for any
length, and the caching simulation with your own order and traffic. It can also send a long prompt twice to a
real model so you see the cached tokens and the price drop.

`docs/guides/lab04_for_managers.md` is a 15-minute guide for colleagues who don't code.
"""),
    md("## Quick check\n\nThree questions on this lab. Type your letters in the second cell; answers are explained there."),
    code('''from llmlab import quiz   # What: Load the quiz. Why: three quick questions show whether the main ideas stuck.
quiz.show(4)
# What: Show Lab 4's three questions. Why: answer them before reading on; recalling is what makes it stick.'''),
    code('''quiz.check(4, quiz.answers(4))
# What: Check the answers (here, the right ones) and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.''',
         '''quiz.check(4, "")      # your answers, e.g. "b a c"
# What: Check your answers and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.'''),
    code('''from llmlab import providers
# What: Load the model-calling helpers again. Why: so this cell also works if you run it on its own.
print(providers.spend_summary())      # what this notebook has cost so far
# What: Print what this notebook has spent on real API calls. Why: know what your experiments cost; a session budget also stops calls before they get expensive.'''),
    code('''from llmlab.playground import launch
# What: Load the playground: an app that does what this notebook did, with buttons instead of code. Why: colleagues who don't code can try attention and caching themselves.
app = launch()   # What: Start it. Why: share the link with your team, so a decision can be agreed together.
# To stop the app when you're done, run: app.close()'''),
    md("""
## Reflect

1. PowerCo adds today's outage notices to the prompt every morning. Where should they go, and what does the
   cache do at 9am?
2. Why does a long conversation get slower and more expensive with every turn, and what helps?
3. A colleague adds a request ID to the top of the system prompt "for logging". What do you tell them?

**Next:** Lab 5: how the model *chooses* each next token (temperature, top-p), and how to make it answer in a
shape your code can read.
"""),
]
