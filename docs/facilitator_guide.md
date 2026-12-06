# Facilitator guide

How to run the LLM Concepts labs with a group: what to set up beforehand, three agendas, what to say at each
lab, and where people get stuck.

## Who it's for

| Group | Uses | Needs |
|---|---|---|
| **Engineers, data people** | the Colab notebooks (Labs 1-7, then the capstone) | a Google account; Python helps |
| **Managers, product owners** | the playground and the 15-20 minute guides in `docs/guides/` | a browser and the link you share |
| **Mixed rooms** | engineers drive the notebooks; managers follow the same step in the playground | both of the above |

Everything runs free with no key (the **offline demo**). Keys make the answers real.

## Before the day (about 1 hour, a week ahead)

1. **Open Lab 0** in Colab and run it. Note anything your network blocks (GitHub, Hugging Face, the API hosts).
2. **Decide on keys.** Options, best first:
   - each participant brings a key with a small limit set in the provider's console;
   - you lend one key per table, saved in their Colab 🔑 Secrets (never pasted into a shared notebook);
   - no keys: everything runs on the offline demo, which shows the *direction* of each effect, not real quality.
3. **Set a spending cap.** Real calls stop once a Python session has spent $2. Change it in the setup cell with
   `providers.set_budget(...)`. A full day with keys typically costs a few dollars a person on Haiku.
4. **Validate and record** (strongly recommended): run `python tools/validate_lessons.py` once with your keys. It
   checks every lesson on real models, writes `docs/validation_report.md`, and records real answers that learners
   without keys then see (labelled *recorded*). Read the report: where a lesson doesn't hold on real models, say so
   in the room. It's a better lesson than the one in the notebook.
5. **Start the playground** for the managers: run the last cell of any lab in Colab and share the public link. It
   lasts as long as that Colab runtime (keep the tab open). Keys typed in the playground stay in each person's browser
   tab.
6. Print or share `docs/quizzes.md` (the answers are in `docs/quiz_answers.md`).

## Agendas

### Half day (3½ hours): managers and mixed rooms, in the playground

| Time | What | Notes |
|---|---|---|
| 0:00 | Why this matters; the 26 concepts map (playground, top) | 10 min |
| 0:10 | **Lab 1** guide: compare models, then the 🏁 Test set | Set the pass mark together: "what does a wrong answer cost us?" |
| 0:35 | **Lab 2** guide: prompt versions on the test set | Point at the regression list, not the score |
| 0:55 | **Lab 3** guide: tokens and cost | Have someone paste a real email in Hindi or with emoji |
| 1:15 | Break | |
| 1:30 | **Lab 4** guide: caching (skip attention if short of time) | The cache-order simulation is the takeaway |
| 1:45 | **Lab 6** guide: check the answer, search, prompt injection | The longest and most important for managers |
| 2:15 | **Lab 5** and **Lab 7** guides, quickly | 10 minutes each |
| 2:35 | Quick checks (all labs, in pairs) | `docs/quizzes.md` |
| 2:50 | Discussion: the "Questions to take back" from each guide | Write the answers down: they are the team's AI policy draft |
| 3:30 | End | |

### Full day (6½ hours of teaching): engineers, in the notebooks

Do the core parts in the room and leave the rest as homework. Every notebook runs end to end with **Run all**, so
skipping a part never breaks a later one.

| Time | Lab | In the room | Homework |
|---|---|---|---|
| 9:00 | 0 + 1 | Setup; Parts A, B (test set, AI grader, "how sure"), C | D, E |
| 10:30 | 2 | Parts A, B (regressions), D | C |
| 11:30 | 3 | Parts A, B, D | C, E |
| 12:30 | Lunch | | |
| 13:15 | 4 | Parts D, E (prompt caching) | A-C (attention, KV cache) |
| 14:00 | 5 | Parts A, C (temperature, JSON with a schema) | B, D |
| 14:45 | 6 | Parts B, C, E, F (grounding, guard, search, injection) | A, D |
| 16:15 | 7 | Parts A, C, D (quantization, sizing a fine-tune, distillation) | B, E (LoRA training) |
| 16:45 | Quick checks; reflection questions; set the capstone | | Capstone (`08_capstone`) |

### Two days: everything

Day 1: Labs 0-4. Day 2: Labs 5-7 and the capstone in the afternoon, with teams presenting their one-page summary
(the capstone's last cell) at the end.

## Lab by lab: what to say, where people get stuck

**Lab 1 · Choose the model.** The point is *evidence*: rule out on the model card, test the rest, pick the
cheapest that passes. Stuck points: people read the offline demo's numbers as real quality. Say it every time:
*the offline demo shows how to read the table, not which model is better*. Part B's ranges surprise people: two
models a few points apart on 69 questions may not differ at all. The AI grader section is a good debate: *who
marks the marker?*

**Lab 2 · Build the prompt.** One change at a time, measured. The best moment is the regression list: the
"say you don't know" rule raises the score *and* breaks some paraphrased and Hinglish questions. Ask the room to
fix those with one more change.

**Lab 3 · Count and price it.** Tokens, not words, are what you pay for. Have someone paste text in another
language. Stuck point: the 4-characters estimate is for English only.

**Lab 4 · The model reads it.** Engineers enjoy attention; managers need only prompt caching: *stable things first,
changing things last*. The "customer name in the system prompt" scenario costs *more* than no caching at all.

**Lab 5 · The model writes.** Temperature for variety, a schema for structure. Claude 5.5 models don't accept
temperature; the notebook says so. Stuck point: "the schema guarantees the JSON is valid" doesn't mean the values
are right.

**Lab 6 · Check the answer.** Hallucinations, grounding with IDs, a guard, search, prompt injection. The forum
post attack is the moment: the planted "$1,000 refund" passes the citation check because it cites the poisoned
post. *A citation is only as trustworthy as its source.* If short of time, do Parts B, C and F.

**Lab 7 · Improve and customise.** Quantization, LoRA, QLoRA, distillation, mostly with numpy so it runs
anywhere. The real LoRA cell needs a Colab GPU and is optional. Ask: *when is fine-tuning the answer, and when
would a better prompt or better documents do?*

**Capstone.** Teams build the PowerCo assistant end to end, choosing at each step, and finish with a one-page
summary for a manager: model, prompt, cost a month, test score with its range, risks and defences.

## When things go wrong

| Symptom | Likely cause | Fix |
|---|---|---|
| "offline demo" appears with a key set | the key isn't in Colab Secrets under the exact name, or notebook access is off | 🔑 panel → toggle *Notebook access*; names in the README |
| "model ID wasn't found" | the provider renamed a model (OpenAI, Gemini and Grok names are unverified) | playground 🔑 panel → *List the models my key can use* → *Use this ID* |
| "spending cap reached" | the session spent its cap | `providers.set_budget(5)` in a cell |
| the playground link stopped | the Colab runtime ended | re-run the launch cell; share the new link |
| open model or LoRA cells are slow | no GPU | Runtime → Change runtime type → T4 GPU, or skip: the numpy parts teach the same thing |
| results differ between two runs | real models vary | that's Lab 1, Part B: run it three times and compare |

## Checking learning

- **Quick checks:** three questions at the end of each notebook (`quiz.show(n)`, `quiz.check(n, "...")`), also in
  `docs/quizzes.md`. Use them in pairs; discuss the wrong answers, not the score.
- **Exercises:** every ✏️ cell has an automatic check. ❌ prints a hint and uses the reference so the notebook runs
  on; the solved notebooks are in `notebooks/solutions/`.
- **Capstone summary:** the best evidence that someone can apply the concepts. Ask each team: *which number on
  your summary would change your decision if it were 10 points worse?*
