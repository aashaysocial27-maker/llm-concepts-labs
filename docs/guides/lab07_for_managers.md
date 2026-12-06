# Lab 7 · Improve & customise · a 15-minute guide for managers

**Concepts covered:** 25 Quantization · 23 LoRA · 24 QLoRA · 26 Distillation
**You need:** the playground link from your facilitator (or an engineer). No code, no account.
Open the **🛠️ Customise** tab, in **Manager view**.

## Why this matters to you
Once an assistant works, the next asks are cheaper, faster, private, and on-brand. Four techniques come up in every
such conversation. You don't need to run them, but you should know what each buys, what it costs, and what it
can't do. Prompting (Lab 2) and grounding (Lab 6) are cheaper to change; customise when they're not enough.

## 1 · Will it fit? (5 min) · concepts 25, 23, 24
Move **Model size** to 7, then 70.
- **Bits per weight** (quantization): storing each number in 8 or 4 bits instead of 16 halves or quarters the memory,
  so a smaller, cheaper server can run it.
- The table compares ways to **fine-tune** (teach the model new behaviour): full fine-tuning needs a cluster;
  **LoRA** trains a tiny add-on (about 0.1% of the numbers); **QLoRA** does that on a 4-bit model, on one small GPU.

> **Takeaway:** fine-tuning is now affordable. The question is whether you should.

## 2 · What fewer bits cost (3 min) · concept 25
Under *Quantization error*, move **Bits** from 8 down to 2. 8-bit is nearly exact; below 4, quality falls fast.

> **Takeaway:** ask "did we re-run our test set on the smaller version?" before any switch.

## 3 · A big model teaches a small one (5 min) · concept 26
Press **Distil**. A big model labels practice tickets once; a tiny model learns from those labels and then sorts
every ticket for almost nothing. Compare the accuracies and the monthly cost line.

> **Takeaway:** distillation makes one narrow job cheap. The student copies the teacher's mistakes and can do
> nothing else, so keep a human-labelled test set and re-check it.

## Fine-tuning is not a knowledge base
A fine-tuned model learns *style and habits* well and *facts* badly: prices and policies change, and a model
doesn't update when the help centre does. Facts belong in documents the model cites (Lab 6).

## Questions to take back to your team
1. What problem would customisation solve that a better prompt or better documents can't?
2. If we fine-tune or distil, who re-tests it, and when?
3. Do the provider's terms allow using its outputs to train another model?
