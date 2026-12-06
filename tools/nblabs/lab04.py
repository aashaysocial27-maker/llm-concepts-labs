"""Lab 4 · The model reads it: transformer (2), self-attention (3), KV cache (17), prompt caching (10),
cache-friendly order (11)."""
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
| A | See a transformer write one token at a time | 2 Transformer | 10 min |
| B | Write self-attention in numpy; see what Asha's words look at | 3 Self-attention | 25 min |
| C | Generate with and without the KV cache; size the cache | 17 KV cache | 15 min |
| D | Cache the prompt start; order the prompt so the cache hits | 10, 11 | 25 min |
| E | The same in the playground | all five | 5 min |

Exercises are marked **✏️**. Each has a check: ✅ means done; ❌ gives a hint and uses a reference answer so
**Run all** always works. Solutions: `notebooks/solutions/`.
"""),
    md("## Setup"),
    code(SETUP),
    code('''import numpy as np, pandas as pd
from IPython.display import HTML, display
from llmlab import inside, models, providers, presets, tokens, keys, checks

LOAD_OPEN_MODEL = False      # True (GPU recommended) to see the real model's attention and next-token guesses
if LOAD_OPEN_MODEL:
    print(providers.load_open_model())'''),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · One token at a time

{concept_tag(2)}

A **transformer** is a stack of identical layers. Each layer lets every token look at the earlier tokens
(**attention**, Part B) and then think about what it saw (a small neural network). After the last layer, the
model scores every token in its vocabulary as the possible *next* token. It picks one, adds it to the text,
and runs again. A 120-token answer is 120 runs.

Here is a tiny transformer in numpy (random weights, so its "words" are just numbers). It is small, but every
part is real: embeddings, causal attention, a feed-forward network, a next-token head.
"""),
    code('''tiny = inside.TinyDecoder(vocab=200, d=64, layers=2)
prompt = [5, 17, 42, 8]
ids, work, secs = tiny.generate(prompt, new_tokens=8)
print("Prompt:", prompt, "→ generated:", ids[len(prompt):])
print(f"{len(tiny.L)} layers × {tiny.d} numbers per token; next-token scores over {tiny.vocab} tokens")'''),
    md("""
Two facts follow from "one token at a time", and you will price both:
- **Reading** the prompt can be done for all tokens at once (fast, in parallel).
- **Writing** is one token after another. Output is slower than input, and (Lab 3) costs about 5× as much.

> **Takeaway (2):** a transformer reads all the tokens it has, scores every possible next token, picks one,
> and repeats. Everything else in this lab is about not doing that work twice.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · Attention: which earlier words matter?

{concept_tag(3)}

In each layer, each token asks a question (its **query**), every earlier token offers a label (its **key**),
and the match decides how much of that token's content (its **value**) to take. In numbers:

`weights = softmax(Q · Kᵀ / √d)` with later tokens masked out, then `output = weights · V`.

**✏️ Exercise 1.** Write `attention(Q, K, V, causal=True)` returning `(output, weights)`. Use `inside.softmax`.
For the **causal mask**, set the scores above the diagonal to `-np.inf` before the softmax, so a token can't
look at tokens after it.
"""),
    code('''def attention(Q, K, V, causal=True):
    d = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d)
    if causal:
        n = scores.shape[0]
        scores = np.where(np.tril(np.ones((n, n), dtype=bool)), scores, -np.inf)
    weights = inside.softmax(scores, axis=-1)
    return weights @ V, weights''',
         '''def attention(Q, K, V, causal=True):
    d = Q.shape[-1]
    # TODO: scores = Q @ K.T / sqrt(d)
    # TODO: if causal, scores above the diagonal -> -np.inf  (hint: np.tril(np.ones((n, n), dtype=bool)))
    # TODO: weights = inside.softmax(scores, axis=-1); return weights @ V, weights
    raise NotImplementedError'''),
    code('''attention = checks.check_attention(attention)
Q = K = V = np.eye(4)
out, w = attention(Q, K, V)
print(np.round(w, 2))'''),
    md("""
Each row sums to 1; the zeros above the diagonal are the mask. Now Asha's message. With the open model loaded
you see its **real** attention (last layer, averaged over heads); without it, a toy whose word vectors were
learned from PowerCo's help articles.
"""),
    code('''pieces, w, source = inside.attention_for(presets.ASHA)
print("Attention from", source)
display(HTML(inside.attention_html(pieces, w)))
for word in ["refund", "duplicate"]:
    i = next((k for k, p in enumerate(pieces) if word in p.lower()), None)
    if i is not None:
        print(f"'{pieces[i].strip()}' looks most at:", ", ".join(f"{p.strip()} ({x:.2f})" for p, x in inside.top_links(pieces, w, i, 4)))'''),
    md("""
Every token attends to every earlier token, so the work grows with the **square** of the length: a prompt
twice as long takes about four times the attention work. That is one reason long prompts are slow, and why
"just send everything" (Lab 3) costs time as well as money.

> **Takeaway (3):** attention lets each token pull in what it needs from earlier tokens. It's what makes
> models understand context, and its cost grows quickly with length.
"""),
    # ---------------------------------------------------------------- C
    md(f"""
## Part C · The KV cache: don't re-read what you've read

{concept_tag(17)}

To write token 101, the model needs every earlier token's key and value, in every layer. Those don't change
once computed. The **KV cache** keeps them, so each step only computes the new token. Same answer, less work.
"""),
    code('''prompt = [i % 200 for i in range(1, 300)]
a = tiny.generate(prompt, 100, use_cache=True)
b = tiny.generate(prompt, 100, use_cache=False)
print("Same tokens with and without the cache:", a[0] == b[0])
print(f"With the cache:    {a[1]:>8,} token-layer computations, {a[2]:.3f} s")
print(f"Without the cache: {b[1]:>8,} token-layer computations, {b[2]:.3f} s  ({b[2] / a[2]:.0f}× slower)")'''),
    md("""
**✏️ Exercise 2.** Count the work per layer. Without the cache, step `t` (from 0) re-reads `prompt_len + t`
tokens. With it, the prompt is read once, then each further step computes one token (the last token's output is
never needed: `prompt_len + new_tokens - 1`, and never negative).
"""),
    code('''def work_without_cache(prompt_len, new_tokens):
    return sum(prompt_len + t for t in range(new_tokens))

def work_with_cache(prompt_len, new_tokens):
    return prompt_len + max(new_tokens - 1, 0)''',
         '''def work_without_cache(prompt_len, new_tokens):
    # TODO: sum of (prompt_len + t) for t = 0 .. new_tokens - 1
    raise NotImplementedError

def work_with_cache(prompt_len, new_tokens):
    # TODO: prompt_len + max(new_tokens - 1, 0)
    raise NotImplementedError'''),
    code('''work_without_cache, work_with_cache = checks.check_kv_work(work_without_cache, work_with_cache)
for p, n in [(400, 120), (20_000, 500), (200_000, 2_000)]:
    print(f"{p:>8,} prompt + {n:>5,} answer: {work_without_cache(p, n) / work_with_cache(p, n):>6,.0f}× less work with the cache")'''),
    md("""
The cache isn't free: it uses **memory**, two vectors per token per layer, for every conversation being
answered at once. That memory, not compute, often limits how many customers one GPU can serve.
"""),
    code('''for n in [1_000, 32_768]:
    mb = inside.kv_cache_bytes(**inside.QWEN_05B, tokens_=n) / 1e6
    print(f"Qwen2.5 0.5B, {n:>6,} tokens: {mb:,.0f} MB of KV cache per conversation (16-bit numbers)")'''),
    md("""
Every API model already uses a KV cache inside each answer: you don't switch it on. It explains why answers
stream token by token at a steady speed, and why long conversations need big GPUs.

> **Takeaway (17):** inside one answer, the model keeps earlier tokens' keys and values instead of recomputing
> them. Less work, more memory.
"""),
    # ---------------------------------------------------------------- D
    md(f"""
## Part D · Prompt caching: re-use the start, across requests

{concept_tag(10, 11)}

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
articles = list(presets.ARTICLES.items())
rows = []
for i, q in enumerate(["When is my bill due?", "How much is the late fee?", "Can I get a paper bill?"]):
    r = providers.run("haiku", providers.Request(user=q, system=presets.POWERCO_SYSTEM, documents=articles, cache=True))
    rows.append({"Request": i + 1, "Question": q, "Input tokens": r.input_tokens, "Read from cache": r.cached_tokens,
                 "Written to cache": r.cache_write_tokens, "Cost": models.usd(r.cost_usd),
                 "Seconds": round(r.latency_s, 2), "Answered by": r.provider})
pd.DataFrame(rows)'''),
    md("""
The first request **writes** the cache (a little more expensive); the next ones **read** it. Now the catch:
the cache only works if the start is the same every time. Here are the parts of a PowerCo request, as a first
draft might order them:
"""),
    code('''blocks = inside.powerco_blocks()
pd.DataFrame([{"Part": n, "Changes": c, "Tokens": tokens.open_tokenizer().count(t), "Starts with": t[:60]}
              for n, t, c in blocks])'''),
    md("""
The date and time come first, and they change every request: so the start is never the same, and nothing is
ever cached.

**✏️ Exercise 3.** Write `cache_friendly(blocks)`: sort the parts so those that never change come first and
those that change every request come last. Use `inside.STABILITY[changes]` as the sort key (Python's `sorted`
keeps parts with the same key in their original order).
"""),
    code('''def cache_friendly(blocks):
    return sorted(blocks, key=lambda b: inside.STABILITY[b[2]])''',
         '''def cache_friendly(blocks):
    # TODO: sorted(...) by inside.STABILITY of each block's third item
    raise NotImplementedError'''),
    code('''cache_friendly = checks.check_cache_friendly(cache_friendly)
print(" → ".join(n for n, _, _ in cache_friendly(blocks)))'''),
    md("Now simulate a busy morning: 200 questions, one every 30 seconds, from 200 different customers."),
    code('''rows = []
for order in inside.ORDERS:
    for m in ["haiku", "sonnet"]:
        s = inside.simulate(inside.scenario(order), n_requests=200, gap_s=30, model_key=m)
        rows.append({"Order": order, "Model": models.get(m).label, "Cached start (tokens)": s["cacheable_tokens"],
                     "Hit rate": f"{s['hit_rate']:.0%}", "Cost": models.usd(s["cost"]),
                     "Without caching": models.usd(s["no_cache_cost"]), "Saving": f"{s['saving']:.0%}"})
pd.DataFrame(rows)'''),
    md("""
The third row is the **silent invalidator**: someone "personalised" the system prompt with the customer's name.
The prompt *looks* stable, but its first lines now differ for every customer, so the cache never hits again,
and nothing errors. On Claude it's worse than no caching at all: every request pays the 1.25× write fee for an
entry nobody reads. Personal details belong at the end, next to the message.

**Break it yourself:** change `gap_s` to 400 (one question every 6–7 minutes). What happens to the hit rate,
and why?

> **Takeaway (10, 11):** a repeated prompt start can be read at about a tenth of the price. Put what never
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
    code('''from llmlab import quiz
quiz.show(4)'''),
    code('''quiz.check(4, quiz.answers(4))''',
         '''quiz.check(4, "")      # your answers, e.g. "b a c"'''),
    code('''from llmlab import providers
print(providers.spend_summary())      # what this notebook has cost so far'''),
    code('''from llmlab.playground import launch
app = launch()
# app.close()'''),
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
