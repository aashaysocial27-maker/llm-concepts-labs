# Lab 1 · Choose the model · a 15-minute guide for managers

**Concepts covered:** 16 Model selection · 19 Reasoning models · 20 Multimodal inputs · 21 Open vs closed · 22 Free LLM APIs
**You need:** the playground link from your facilitator (or an engineer). No code, no account.
At the top of the playground, choose **Manager view**.

## Why this matters to you
Models from the same company differ in price by 40×, and across companies even more. "Use the best model" wastes
money; "use the cheapest" risks wrong answers to customers. This tab shows how to choose with evidence: the
**smallest model that passes your own test**.

## 1 · Two models, one question (4 min) · concepts 16, 19
Open **🆚 Compare A/B**, pick the experiment *Model choice: Haiku vs Opus, same prompt*, and press **Run A and B**.
- Read the table under the answers: price per answer and per month, speed, and **thinking**: Opus writes hidden
  working before it answers. You pay for those tokens and wait for them.
- Try *Two companies: Claude Haiku vs OpenAI small*. If no key is set, a 🔑 note says so and the free offline demo
  answers instead.

> **Takeaway:** a bigger model is slower and costs more per answer; whether it's *better for this job* is a
> separate question.

## 2 · Test, don't guess (6 min) · concept 16
Open **🏁 Test set**. Keep *Models*, set the pass mark to 75%, and press **Run the test set**.
- 69 PowerCo questions with known answers are asked of every model: plain ones, the same facts in customers'
  words, messy typing, Hinglish, sums, and 11 that PowerCo's articles can't answer (a good model says "I don't
  know" to those).
- The line at the top names the **cheapest model that passes**. Move the **pass mark** to 70%, then 85%.
- Read *What each run got wrong*: the hard questions and the unanswerable ones separate the models.
- *Probably between* gives each score as a range: with 69 questions, two models a few points apart may not
  really differ. Ask for more questions before betting the budget on a small gap.
- Change **Marked by** to a model to use an **AI grader**: it accepts right answers in other words ("ten
  working days") and fails answers that add an invented promise. Before trusting it, the engineers check it
  against answers people marked (Lab 1, Part B).

> **Takeaway:** the pass mark is a business decision (what does a wrong answer cost us?). The model choice
> follows from it.

## 3 · A screenshot instead of words (3 min) · concept 20
Back in **🆚 Compare A/B**, open *Image*, click **Use Asha's bank statement**, choose Haiku on A and the small open
model on B, and run.
- Haiku reads the statement; the open model can't read images at all (the notes say "the image was not sent").

> **Takeaway:** "reads images" is a hard requirement you can check on the model card, before any testing.

## 4 · Rent or run your own? (2 min) · concepts 21, 22
Pick *Open vs closed: Haiku vs the small open model*. The open model is free per answer but weaker, and someone
must run the servers. Free tiers and trial credits are for learning; read their terms before using customer data.

> **Takeaway:** closed models are rented, strongest, and send data to the provider. Open models give control and
> privacy, at the cost of hardware and people.

## Questions to take back to your team
1. What's our pass mark for each AI job, and who decided it?
2. Do we have a test set of our own questions with known answers, including ones we *can't* answer?
3. Are we using one big model for everything, when a small one would pass for some jobs?

*Model names and prices for OpenAI, Gemini and Grok are marked unverified and change often. Without keys, the offline
demo answers: it shows how to read the tables, not which model is better.*
