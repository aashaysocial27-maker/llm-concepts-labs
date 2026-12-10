# Lab 4 · The model reads it · a 15-minute guide for managers

**Concepts covered:** 14 Transformer · 15 Self-attention · 16 KV cache · 17 Prompt caching · 18 Cache-friendly order
**You need:** the playground link from your facilitator (or an engineer). No code, no account.
Open the **🧠 Inside & caching** tab, in **Manager view**.

## Why this matters to you
You don't need the maths. You need three consequences: long prompts are slow, long conversations get expensive, and
sending the same instructions every time can cost **a tenth** as much, if engineers put things in the right order.
That last one is often the biggest saving available.

## 1 · What the model pays attention to (3 min) · concepts 14, 15
Press **Show attention**. Each row is a word reading the words before it; darker means more attention.
- A model reads everything it's given, every time, and each word looks at every earlier word. Twice the text is
  about four times this work.

> **Takeaway:** "just send everything" costs time, not only money.

## 2 · Writing gets slower without a memory (3 min) · concept 16
Move **Prompt tokens** and **Answer tokens**. The **KV cache** is the model's short-term memory while it writes:
without it, the work would be hundreds of times larger. Move **Conversations answered at once**: that memory is
often what limits how many customers one server can handle.

## 3 · Pay a tenth for repeated instructions (6 min) · concepts 17, 18
Under *Prompt caching*, press **Simulate**.
- **Date first (as drafted):** the date and time sit at the top, so the start of the prompt changes every request
  and nothing is ever re-used.
- **Stable first:** instructions and articles first, changing parts last. Most of the prompt is read from the cache:
  the saving column shows the difference.
- **Customer's name in the system prompt:** looks harmless, breaks caching completely, and on Claude costs *more*
  than no caching (every request pays to write a cache nobody reads). Nothing warns you.
- Move **Seconds between requests** above 300: the cache expires after 5 minutes of no use.

Press **Send twice to the model above** to see a real provider's cached-token count (with a key).

> **Takeaway:** what never changes goes first, what changes goes last, and someone checks the cached-token numbers
> after every prompt change.

## Questions to take back to your team
1. Do we send the same long instructions or documents with every request? Are they cached?
2. Who checks the cache hit rate, and would we notice if a change broke it?
3. Do we put anything personal or time-stamped at the top of our prompts?
