"""Lab 7 · Improve & customise: quantization (25), LoRA (23), QLoRA (24), distillation (26)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md

NAME = "07_improve_and_customise"

CELLS = [
    md(f"""
# Lab 7 · Improve & customise

{colab_badge(NAME)}

**Time:** about 80 minutes · **Level:** intermediate to advanced · **Runs:** free (numpy); optional real LoRA on a GPU

PowerCo's assistant works. Now the questions change: can it be **cheaper**, **faster**, run on **our own
hardware**, and sound like **PowerCo** every time? Four techniques answer them: store the model in fewer bits
(**quantization**), teach it new behaviour by training a tiny add-on (**LoRA**), do that on a small GPU
(**QLoRA**), and train a small model to copy a big one on one job (**distillation**). You do each one in numpy,
then size it for real models.

Prompting (Lab 2) and grounding (Lab 6) come first: they're cheaper and quicker to change. Customise when they
aren't enough.
"""),
    concept_header(7),
    md("""
| Part | You do | Concept | Time |
|---|---|---|---|
| A | Quantize weights to 8, 4, 2 bits; see size and errors | 25 Quantization | 20 min |
| B | Train a LoRA adapter in numpy; count what it trains | 23 LoRA | 20 min |
| C | Size a fine-tune: full vs LoRA vs QLoRA on real GPUs | 24 QLoRA | 15 min |
| D | Distil a big model's ticket labels into a tiny free model | 26 Distillation | 20 min |
| E | Optional: real LoRA on the open model (GPU); the playground | 23, 24 | 10 min |

Exercises are marked **✏️**. Each has a check: ✅ means done; ❌ gives a hint and uses a reference answer so
**Run all** always works. Solutions: `notebooks/solutions/`.
"""),
    md("## Setup"),
    code(SETUP),
    code('''import numpy as np, pandas as pd
# What: Load numpy for maths on arrays of numbers, and pandas for tables. Why: a model is just big arrays of numbers, and we compare options in tables.
from llmlab import customise, models, providers, keys, checks
# What: Load the course helpers: customisation tools, model cards, model calls, keys and checks. Why: they let you try shrinking and tuning models without a GPU farm.'''),
    # ---------------------------------------------------------------- A
    md(f"""
## Part A · Fewer bits per weight

{concept_tag(25)}

A model is billions of numbers (weights), usually stored in 16 bits each. **Quantization** stores each one in
fewer bits: 8, 4, even 2. The weights are rounded to a small set of levels, with one **scale** per group of
weights to map them back. Smaller means it fits on a cheaper GPU, and often runs faster; rounding means it's
slightly less exact.
"""),
    code('''for name, params in [("Qwen2.5 0.5B (the open model)", 0.5e9), ("A 7B model", 7e9), ("A 70B model", 70e9)]:
    # What: Three model sizes: the small open model, 7 billion and 70 billion numbers. Why: the sizes PowerCo might run on its own servers.
    print(f"{name:32}" + "".join(f"{b:>3}-bit: {customise.model_memory_gb(params, b):6.1f} GB   " for b in (16, 8, 4)))
    # What: Print the memory each needs at 16, 8 and 4 bits per number. Why: memory decides which GPU you rent, and so the monthly bill.'''),
    md("""
**✏️ Exercise 1.** Write `quantize(w, bits, group_size=None)` and `dequantize(q, scales, shape)`.
- `levels = 2**(bits-1) - 1` (127 for 8 bits, 7 for 4 bits).
- Reshape `w` to rows of `group_size` (or one row: `(1, -1)`), and take one scale per row: `max(|w|) / levels`.
- `q = clip(round(w / scale), -levels, levels)` as `np.int8`.
- `dequantize`: `(q * scales).reshape(shape)`.
"""),
    code('''def quantize(w, bits, group_size=None):
    # What: Define quantizing: store each number in fewer bits. Why: fewer bits means a smaller, cheaper server for the same model.
    levels = 2 ** (bits - 1) - 1
    # What: The largest whole number the bits can hold on each side of zero. Why: every weight will be rounded to one of these steps.
    flat = w.reshape(-1, group_size) if group_size else w.reshape(1, -1)
    # What: Split the weights into groups, or keep them as one row. Why: a scale per small group keeps more detail than one scale for everything.
    scales = np.abs(flat).max(axis=1, keepdims=True) / levels
    # What: Each group's scale: its largest value divided by the number of steps. Why: so the biggest weight lands on the top step.
    scales[scales == 0] = 1.0
    # What: Avoid dividing by zero for a group of zeros. Why: a crash here would stop the whole conversion.
    q = np.clip(np.round(flat / scales), -levels, levels).astype(np.int8)
    # What: Divide by the scale, round to a step, keep within range, store as small integers. Why: this rounding is where the saving, and the error, come from.
    return q, scales   # What: Return the integers and the scales. Why: both are needed to rebuild the weights.

def dequantize(q, scales, shape):
    # What: Define rebuilding the weights from integers and scales. Why: the model computes with the rebuilt values.
    return (q.astype(np.float32) * scales).reshape(shape)
    # What: Multiply back by the scale and restore the original shape. Why: close to the original, but not exact.''',
         '''def quantize(w, bits, group_size=None):
    # What: Define quantizing: store each number in fewer bits. Why: fewer bits means a smaller, cheaper server for the same model.
    levels = 2 ** (bits - 1) - 1
    # What: The largest whole number the bits can hold on each side of zero. Why: every weight will be rounded to one of these steps.
    # TODO: flat = w reshaped to (-1, group_size), or (1, -1) without groups
    # TODO: scales = max |value| per row / levels (keepdims=True); q = clip(round(flat / scales)) as np.int8
    #   Why: fewer bits per number is what lets a model fit a cheaper GPU.
    raise NotImplementedError

def dequantize(q, scales, shape):
    # What: Define rebuilding the weights from integers and scales. Why: the model computes with the rebuilt values.
    # TODO: (q * scales) reshaped to shape
    #   Why: the model uses these rebuilt numbers, so this is where any quality loss shows.
    raise NotImplementedError'''),
    code('''quantize, dequantize = checks.check_quantize(quantize, dequantize)
# What: Check your functions. Why: the measurements below depend on them.
w = customise.open_model_layer()
# What: Try to get a real weight matrix from the open model. Why: real weights show real errors.
source = "a real weight matrix from the open model" if w is not None else "random weights shaped like a model's"
# What: Note where the weights came from. Why: always know whether results are real or simulated.
if w is None:
    # What: If the real model isn't loaded, make random weights of the same shape and spread. Why: the notebook still works without the download.
    w = np.random.default_rng(0).normal(0, 0.02, (896, 896))
rows = []   # What: Start an empty list of results. Why: one row per setting.
for bits in (8, 4, 3, 2):   # What: Try 8, 4, 3 and 2 bits. Why: find where the saving starts to hurt.
    for gs in (None, 64):
        # What: With one scale for the whole matrix, or one per 64 weights. Why: see how much groups help.
        q, s = quantize(w, bits, gs)   # What: Quantize the weights. Why: shrink them.
        err = np.abs(dequantize(q, s, w.shape) - w).mean() / np.abs(w).mean()
        # What: Rebuild them and measure the average error relative to the weights' size. Why: a percentage is easy to judge.
        rows.append({"Bits": bits, "Scale per": "whole matrix" if gs is None else f"{gs} weights",
                     "Average error": f"{err:.1%}", "Size vs 16-bit": f"{bits / 16:.0%}"})
        # What: Record bits, grouping, error and size. Why: the trade-off in one row.
print("Quantizing", source)   # What: Print the weights' source. Why: real or simulated.
pd.DataFrame(rows)   # What: Show the table. Why: 8 bits is nearly free; below 4 the error grows fast.'''),
    md("Does rounding change what the model *says*? Quantize the tiny transformer from Lab 4 and compare its next-token choice with the full-precision one:"),
    code('''# For several bit widths, measure how often a quantized toy model still picks the same next word, with and without
pd.DataFrame([{"Bits": b, "Same next token (scale per matrix)": f"{customise.quantized_decoder_agreement(b, None):.0%}",
               "Same next token (scale per 32 weights)": f"{customise.quantized_decoder_agreement(b, 32):.0%}"}
              for b in (8, 6, 4, 3, 2)])
# What: groups. Why: error in numbers matters only if it changes the answers.'''),
    md("""
8 bits is nearly lossless; below 4, quality falls off a cliff. Smaller groups help a lot. This tiny random
model is more fragile than a real LLM: production 4-bit methods (which pick roundings more cleverly) usually
lose little on real models. But "usually" isn't a guarantee: **run your test set (Lab 1) on the quantized
model** before you switch.

Closed models are quantized by their providers, out of sight; it's one reason cheaper tiers exist. With open
models it's your choice.

> **Takeaway (25):** fewer bits per weight, a smaller and often faster model, slightly less exact. 8-bit is safe;
> test 4-bit on your own questions.
"""),
    # ---------------------------------------------------------------- B
    md(f"""
## Part B · LoRA: train a small add-on, not the whole model

{concept_tag(23)}

**Fine-tuning** keeps training a model on your examples so the behaviour is built in, not prompted. Training all
7 billion weights needs huge GPUs. **LoRA** freezes them and, next to chosen weight matrices `W`, trains two thin
ones, `B` (d × r) and `A` (r × d), so the layer becomes `W + B·A`. With rank `r = 8` on a 4096-wide layer, that's
65,536 numbers instead of 16.8 million.

**✏️ Exercise 2.** Write `lora_params(d_in, d_out, r)`: the numbers in `A` (r × d_in) and `B` (d_out × r).
"""),
    code('''def lora_params(d_in, d_out, r):
    # What: Define the count of numbers LoRA trains for one weight matrix. Why: LoRA adapts a model by training two thin matrices instead of the whole one.
    return r * d_in + d_out * r
    # What: Rank times inputs, plus outputs times rank. Why: far fewer numbers to train and store than the full matrix.''',
         '''def lora_params(d_in, d_out, r):
    # What: Define the count of numbers LoRA trains for one weight matrix. Why: LoRA adapts a model by training two thin matrices instead of the whole one.
    # TODO: numbers in A (r x d_in) plus numbers in B (d_out x r)
    #   Why: fewer trainable numbers means a cheaper GPU and a small file per customer or task.
    raise NotImplementedError'''),
    code('''lora_params = checks.check_lora_params(lora_params)   # What: Check your function. Why: the counts below depend on it.
for r in (4, 8, 16, 64):   # What: Try four ranks. Why: higher rank adapts more, at more cost.
    t = customise.lora_total(r, targets=("q", "v"))
    # What: Count the trainable numbers for LoRA on two matrix types in every layer of a 7B model. Why: the usual starting choice.
    print(f"LoRA rank {r:>2} on the q and v matrices of a 7B model: {t:>12,} trainable numbers = {t / 7e9:.3%} of the model")
    # What: Print the count and its share of the model. Why: a tiny share of the model is trained.'''),
    md("""
Can such a small add-on learn anything useful? Many real changes in behaviour turn out to be **low-rank**:
they need few directions. Train LoRA in numpy on a layer whose new behaviour has rank 4:
"""),
    code('''rows = []   # What: Start an empty list of results. Why: one row per rank.
for r in (1, 2, 4, 8):   # What: Try ranks 1, 2, 4 and 8. Why: find the smallest rank that learns the task.
    losses, n = customise.train_lora(rank=r)
    # What: Train a small LoRA and get its error over time and its size. Why: see how well each rank learns.
    rows.append({"LoRA rank": r, "Trainable numbers": n, "Full layer": 64 * 64,
                 "Error at start": f"{losses[0]:.4f}", "Error after training": f"{losses[-1]:.5f}"})
    # What: Record rank, size, the full layer's size, and the error before and after. Why: compare cost with quality.
pd.DataFrame(rows)   # What: Show the table. Why: a small rank is often enough.'''),
    md("""
Rank 4 learns it completely with an eighth of the numbers; rank 1 and 2 can't. `B` starts at zero, so training
begins exactly at the original model, and the adapter is a separate small file: one base model can serve many
adapters (PowerCo's support style, a sales style, ...).

What LoRA is good for: a consistent **style and format**, a **narrow task** done better and with shorter prompts,
company **vocabulary**. What it's bad for: **facts that change** (prices, policies): those belong in documents
(Lab 6), which you can update in a minute.

> **Takeaway (23):** LoRA fine-tunes by training a tiny low-rank add-on next to frozen weights: a fraction of a
> percent of the numbers, the same base model, swappable adapters.
"""),
    # ---------------------------------------------------------------- C
    md(f"""
## Part C · QLoRA: fine-tune on one small GPU

{concept_tag(24)}

LoRA shrinks what you *train*, but the frozen base model still sits in GPU memory in 16 bits. **QLoRA** stores
the frozen base in **4 bits** (Part A) and trains the LoRA add-on in higher precision on top. Memory, roughly:
- **full fine-tuning:** about 16 bytes per weight (the weights, their gradients, and the optimizer's state),
- **LoRA:** 2 bytes per frozen weight, plus 16 bytes per trainable one,
- **QLoRA:** 0.5 bytes per frozen weight, plus 16 bytes per trainable one.

**✏️ Exercise 3.** Write `finetune_memory_gb(params, method, trainable=0)` with `customise.BYTES[method]` bytes per
base weight, plus `trainable * 16` bytes unless the method is `"full"`; in GB (÷ 1e9).
"""),
    code('''def finetune_memory_gb(params, method, trainable=0):
    # What: Define the memory needed to fine-tune a model, by method. Why: memory decides which GPU you rent.
    extra = 0 if method == "full" else trainable * 16
    # What: LoRA methods also store extra data for each trainable number. Why: the training state for the small part being trained.
    return (params * customise.BYTES[method] + extra) / 1e9
    # What: Bytes per model number by method, plus the extra, in GB. Why: full fine-tuning needs far more than LoRA or QLoRA.''',
         '''def finetune_memory_gb(params, method, trainable=0):
    # What: Define the memory needed to fine-tune a model, by method. Why: memory decides which GPU you rent.
    # TODO: params * customise.BYTES[method], plus trainable * 16 unless method == "full"; / 1e9
    #   Why: the method you pick decides the size of GPU, and so the cost of training.
    raise NotImplementedError'''),
    code('''finetune_memory_gb = checks.check_finetune_memory(finetune_memory_gb)
# What: Check your function. Why: the table below depends on it.
rows = []   # What: Start an empty list of results. Why: one row per model and method.
for name, params, trainable in [("7B", 7e9, customise.lora_total(16)), ("70B", 70e9, customise.lora_total(16) * 8)]:
    # What: Two sizes: 7B and 70B, with their LoRA trainable counts. Why: costs grow very differently with size.
    for method in ("full", "lora", "qlora"):
        # What: Three methods: full, LoRA and QLoRA. Why: compare them like for like.
        gb = finetune_memory_gb(params, method, trainable)
        # What: Work out the memory. Why: the number that picks the GPU.
        fits = next((g for g, mem in customise.GPUS if gb * 1.2 <= mem), "several GPUs")   # +20% for activations
        # What: Find the smallest GPU that fits, with 20% extra for working memory. Why: turns GB into a rental decision.
        rows.append({"Model": name, "Method": method.upper() if method != "full" else "Full fine-tune",
                     "Memory (GB, before activations)": round(gb, 1), "Smallest GPU that fits": fits})
        # What: Record model, method, memory and GPU. Why: the decision in one row.
pd.DataFrame(rows)   # What: Show the table. Why: QLoRA can tune a big model on one affordable GPU.'''),
    md("""
QLoRA is what made fine-tuning a 7B model possible on a free Colab GPU. The price: training is slower (weights
are unpacked from 4 bits on the fly), and the result inherits a little of quantization's error.

> **Takeaway (24):** QLoRA = a 4-bit frozen base + a trainable LoRA add-on. It turns "a cluster" into "one
> small GPU".
"""),
    # ---------------------------------------------------------------- D
    md(f"""
## Part D · Distillation: a big model teaches a small one

{concept_tag(26)}

PowerCo sorts 50,000 tickets a day. A big model sorts them well, at a price per ticket. **Distillation**: let the
big model (the **teacher**) label practice messages once, train a small model (the **student**) on those labels,
then run the student on everything. Here the student is deliberately tiny, a word-counting classifier, so you can
see the whole idea in seconds. In practice the student is a small LLM fine-tuned (often with LoRA) on the
teacher's answers.
"""),
    code('''TEACHER = "sonnet"          # any model; you'll be asked for its key
# What: Choose a big teacher model. Why: its answers will train a much smaller student.
keys.need(TEACHER)
# What: Make sure there's a key for it, or the offline demo stands in. Why: the provider bills per call; the key never appears in the notebook.
d = customise.distill(TEACHER, n_train=160)
# What: Have the teacher label 160 practice messages and train a small student on them (distillation). Why: the student then does the job at a tiny cost.
print(f"Teacher labelled 160 practice messages for {models.usd(d['labelling_cost'])} (answered by {', '.join(d['providers'])})")
# What: Print what labelling cost and who answered. Why: a one-off cost to set against monthly savings.
print(f"On 30 real tickets with human labels: teacher {d['teacher_accuracy']:.0%}, student {d['student_accuracy']:.0%}; "
      f"they agree on {d['agreement']:.0%}")
# What: Print the teacher's and student's accuracy on 30 real tickets, and how often they agree. Why: check the student is good enough before replacing the teacher.
pd.DataFrame(d["rows"])   # What: Show the results. Why: see where they disagree.'''),
    code('''per_day = 50_000   # What: Assume 50,000 tickets a day. Why: a realistic volume for a utility.
teacher_month = d["teacher_cost_per_ticket"] * per_day * 30
# What: Work out the teacher's monthly cost at that volume. Why: the bill if every ticket goes to the big model.
print(f"Teacher on every ticket: {models.usd(teacher_month)} a month")   # What: Print it. Why: the cost to beat.
print(f"Student on every ticket: about $0 a month in API fees (it runs on any server), "
      f"after a one-off {models.usd(d['labelling_cost'])} of labelling")
# What: Print the student's cost: no API fees after the one-off labelling. Why: the saving distillation buys.
print(f"The student is {d['student_size']:,} numbers; the teacher has billions.")
# What: Print how small the student is. Why: small enough to run on any server.'''),
    md("""
The student copies the teacher, mistakes included, and is only good at the one job it was trained for: ask it
about refunds and it still answers with a label. Keep a test set with human labels (like the 30 here) and
re-check the student whenever the teacher or the tickets change.

Check the provider's terms before distilling: some don't allow using their outputs to train other models.

> **Takeaway (26):** a big model's answers become training data for a small one. Much cheaper and faster on one
> narrow job; only as good as the teacher, and only on that job.
"""),
    # ---------------------------------------------------------------- E
    md("""
## Part E · Optional: real LoRA on the open model

On a GPU runtime (Colab: **Runtime → Change runtime type → T4 GPU**), this trains a rank-8 LoRA adapter on the
small open model's attention, using six answers in PowerCo's house style, then asks a new question before and
after. It installs `peft` and takes a minute or two. It's off by default.
"""),
    code('''RUN_REAL_LORA = False   # What: The switch: run a real LoRA fine-tune? Why: off by default because it needs a GPU.
if RUN_REAL_LORA:   # What: If it's on: Why: only then install and train.
    import subprocess, sys   # What: Load tools to run a command. Why: to install the LoRA library.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
    # What: Install the LoRA library (peft). Why: it isn't installed by default.
    try:   # What: Try the demo, catching any error. Why: a failed download shouldn't stop the notebook.
        out = customise.real_lora_demo(steps=60)
        # What: Fine-tune the open model for 60 steps with LoRA. Why: the real version of what you simulated.
        print(f"Trainable: {out['trainable']:,} of {out['total']:,} numbers ({out['trainable_share']:.2%})")
        # What: Print how many numbers were trained, of how many. Why: confirm the small share.
        print(f"Training loss {out['first_loss']:.2f} -> {out['last_loss']:.2f}")
        # What: Print the training loss before and after. Why: it should fall.
        print("\\nBefore:", out["before"]); print("\\nAfter: ", out["after"])
        # What: Print an answer before and after training. Why: see the change in behaviour.
    except Exception as e:
        print("Couldn't run the real LoRA demo:", e)   # What: If it failed, print why. Why: so you can fix the setup.
else:
    print("Skipped. Set RUN_REAL_LORA = True on a GPU runtime to try it.")
    # What: Otherwise say it was skipped and how to run it. Why: so the learner knows the option exists.'''),
    md("""
Expect the *style* to change (greeting, sign-off, citation) after six examples, and the *facts* to stay
unreliable: the exit fee wasn't in the training answers. That's the takeaway from Part B, seen for real.

### In the playground

The **🛠️ Customise** tab: memory for any model size at any bit width, the LoRA and QLoRA calculator with GPU fit,
quantization error, and distillation with the teacher of your choice.

`docs/guides/lab07_for_managers.md` is a 15-minute guide for colleagues who don't code.
"""),
    md("## Quick check\n\nThree questions on this lab. Type your letters in the second cell; answers are explained there."),
    code('''from llmlab import quiz   # What: Load the quiz. Why: three quick questions show whether the main ideas stuck.
quiz.show(7)
# What: Show Lab 7's three questions. Why: answer them before reading on; recalling is what makes it stick.'''),
    code('''quiz.check(7, quiz.answers(7))
# What: Check the answers (here, the right ones) and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.''',
         '''quiz.check(7, "")      # your answers, e.g. "b a c"
# What: Check your answers and read why each is right. Why: the explanations show why each wrong option is tempting, which is where real decisions go wrong.'''),
    code('''from llmlab import providers
# What: Load the model-calling helpers again. Why: so this cell also works if you run it on its own.
print(providers.spend_summary())      # what this notebook has cost so far
# What: Print what this notebook has spent on real API calls. Why: know what your experiments cost; a session budget also stops calls before they get expensive.'''),
    code('''from llmlab.playground import launch
# What: Load the playground: an app that does what this notebook did, with buttons instead of code. Why: colleagues who don't code can try making models smaller and cheaper themselves.
app = launch()   # What: Start it. Why: share the link with your team, so a decision can be agreed together.
# To stop the app when you're done, run: app.close()'''),
    md("""
## Reflect

1. PowerCo wants replies in its brand voice. Would you use a longer system prompt, few-shot examples, or LoRA?
   What would make you move from one to the next?
2. Legal asks whether a fine-tuned model "knows" the current refund policy. What do you answer?
3. You distilled ticket sorting into a small model. What do you monitor after launch?

**You've finished the seven labs.** The decks' five chains (Cost, Memory, Control, Truth, Customise) now each
have code you've run. The map in the playground shows all 26 concepts and where you tried each one.
"""),
]
