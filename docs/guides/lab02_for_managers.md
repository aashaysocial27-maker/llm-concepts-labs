# Lab 2 · Build the prompt · a 15-minute guide for managers

**Concepts covered:** 7 System prompts · 6 Prompt engineering · 8 Few-shot examples · 18 Chain of thought
**You need:** the playground link from your facilitator (or an engineer). No code, no account.
At the top of the playground, choose **Manager view**.

## Why this matters to you
The instructions given to a model (the **prompt**) are product decisions written in plain language: tone, what it
may say, what to do when unsure. A better prompt is often cheaper than a bigger model. This tab shows each change
measured, like any other product change.

## 1 · Standing instructions (4 min) · concepts 7, 6
Open **🆚 Compare A/B** and pick *System prompt: none vs PowerCo's rules*. Run it.
- The **system prompt** is sent with every message; the customer never sees it.
- Side B has rules: be brief, answer only from the documents, cite sources, say "I don't know" when unsure.
  Compare the answers: B cites the policy and stays short.

> **Takeaway:** good rules are short, specific and checkable by a colleague.

## 2 · Show, don't tell (3 min) · concept 8
Pick *Few-shot: house style from examples*. Side B has two example answers in PowerCo's style. The answer copies the
greeting, the sign-off and the citation style without a single rule about them.

> **Takeaway:** two or three good examples teach a format faster than paragraphs of instructions.

## 3 · Steps before the answer (3 min) · concept 18
Pick *Chain of thought: direct vs step by step*. Side B is asked to think step by step. It writes more (and costs
more), and on multi-step questions it is more often right.

## 4 · Measure every change (5 min) · concepts 6, 7, 8, 18
Open **🏁 Test set**, choose **Prompt versions**, tick Claude Haiku first, and run.
- Five versions, each one change: nothing → a role → rules → examples → steps. Read how *Correct*, *Says "I
  don't know" when it should* and *Cites sources* move.
- The top line names the first version that passes your mark. Compare with Lab 1: a better prompt on a small
  model can pass where it needed a bigger model before.

> **Takeaway:** change one thing, test, and check what got *worse* as well as what got better.

## Questions to take back to your team
1. Who owns our system prompts, and are changes reviewed and tested before release?
2. Do our prompts say what to do when the answer isn't known?
3. Have we tried improving the prompt before paying for a bigger model?
