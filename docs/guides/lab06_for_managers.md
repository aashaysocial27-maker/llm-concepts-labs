# Lab 6 · Check the answer · a 15-minute guide for managers

**Concepts covered:** 14 Hallucinations · 15 Grounding with IDs
**You need:** the playground link from your facilitator (or an engineer). No code, no account.
Open the **✅ Check the answer** tab, in **Manager view**.

## Why this matters to you
AI answers can be fluent, confident and wrong: a refund promised in 3 days when the policy says 5, a fee that
doesn't exist. These **hallucinations** sound exactly like correct answers. This tab shows how to make every claim
point to a source, and how to check that automatically before a customer sees it.

## 1 · Confident and wrong (4 min) · concept 14
Type *How much is the late payment fee?* in **Question**, and press **Answer WITHOUT documents**.
- The answer names a fee. PowerCo's real fee is $5. The line under the table lists numbers that appear in **no**
  PowerCo article: invented.

> **Takeaway:** a model fills gaps with what's typical. The more specific it sounds, the more it needs checking.

## 2 · Sources with IDs (5 min) · concept 15
Press **Answer WITH documents and citation rules**. Each fact now ends with a source ID in brackets, and the table
checks each claim: is there a citation, was that source given, and does it say this?

Now edit the answer box: change a number, or delete a citation, and press **Check every claim**. Watch the
verdicts turn ❌, and see what the **guard** sends instead: only supported claims, or "I don't know" and the phone
number.

> **Takeaway:** no source, no claim. A program can check this on every answer; people can't.

## 3 · The trade-off (5 min) · concepts 14, 15
Press **Run** under *The test set three ways*. Compare *Correct* and **Wrong but confident** for no documents,
documents with rules, and with the guard. The guard lowers the risk further, but on a weak model it also blocks
correct answers that forgot to cite, so more customers hear "I don't know".

> **Takeaway:** decide per job which costs more: a wrong answer, or a call to the helpline.

## Questions to take back to your team
1. Which answers must never go out without a source? Which are low-risk?
2. Who owns the documents the AI cites, and how fast does a policy change reach them?
3. What do we measure: accuracy alone, or also *wrong but confident*?
