# Lab 5 · The model writes · a 15-minute guide for managers

**Concepts covered:** 19 Temperature & top-p · 20 Structured outputs
**You need:** the playground link from your facilitator (or an engineer). No code, no account.
Open the **🎲 Next token & JSON** tab, in **Manager view**.

## Why this matters to you
Two settings decide whether AI output can be trusted by other systems: how **random** the wording is, and whether
the answer comes in a **fixed shape** your software can read. Getting the second wrong is a common reason AI
projects need "a human to tidy up" forever.

## 1 · How the next word is chosen (5 min) · concept 19
The bars show the model's top guesses for the next word after *"Your bill is"*.
- Move **Temperature** down to 0: one guess takes everything. The same question always gets the same wording.
- Move it up to 2: unlikely words get a real chance. Read the five toy runs underneath: they drift into nonsense.
- **Top-p** cuts the long tail of unlikely words.

> **Takeaway:** temperature controls randomness, not intelligence. Low for support answers and data; higher only
> for brainstorming. Some models (Claude 5.5) don't let you change it at all.

## 2 · Answers software can use (8 min) · concept 20
Under *Structured outputs*, press **Sort the tickets**. PowerCo's 30 tickets are sorted three ways:
- **Asked in words** ("reply in JSON…"): many replies have a sentence around them, a code fence, `High` instead of
  `high`, or a missing field. Software can't use those. The second table lists them.
- **Words + cleaning code:** engineers write code to tidy replies. Better, but wrong values still get through.
- **Schema:** the expected shape is sent with the request, and every reply is valid.

Look at *Intent right*: a schema guarantees the **shape**, not the **truth**.

> **Takeaway:** when software reads the answer, require structured outputs, then test that the values are right.

## Questions to take back to your team
1. Which of our AI outputs are read by software rather than people? Do they use structured outputs?
2. How much clean-up code (or manual tidying) do we maintain because of loose formats?
3. Who checks that the *values* are right, not just valid?
