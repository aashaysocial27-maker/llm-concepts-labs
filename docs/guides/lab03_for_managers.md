# Lab 3 · Count & price it · a 15-minute guide for managers

**Concepts covered:** 10 Tokenization · 11 Token estimation · 12 Context window · 13 Token pricing
**You need:** the playground link from your facilitator (or an engineer). No code, no account.
At the top of the playground, choose **Manager view**, then open the **🔤 Tokens & cost** tab.

## Why this matters to you
Every AI answer is billed by **tokens**: the pieces of text the model reads and writes. Tokens decide the monthly
bill, whether a long document can be used at all, and how fast answers come back. Ten minutes with this tab and
you can sanity-check any AI cost estimate.

## 1 · See what a token is (3 min) · concept 10
The coloured boxes are tokens. The sample is Asha's message: *"I was charged twice… ₹1,200"*.
- Count the boxes against the words. A token is often a whole common word, sometimes a piece of one.
- Pick the **Hindi** sample, then **Emoji and slang**. Same kind of message, many more tokens.

> **Takeaway:** customers writing in other languages, or with emoji and codes, cost more per message.

## 2 · Check the estimate (3 min) · concept 11
The table compares real token counts with the common rule *"4 characters is about 1 token"*.
- On the English sample the rule is close. On Hindi, codes and JSON it can be off by more than half.

> **Takeaway:** ask "was this estimate measured on *our* text?" before you trust a budget.

## 3 · Will it fit? (4 min) · concept 12
The **context window** is how much one request can hold. Pick *A help article* and drag **Paste it this many
times** to the right.
- The small open model runs out of room first (32,768 tokens); Claude models hold 1,000,000.
- Watch the **Fits?** column turn to *NO*.

> **Takeaway:** a bigger window lets you send more, but every token sent is paid for, every time.

## 4 · What it costs (5 min) · concept 13
The price table shows the cost per answer, per day and per 30 days, at the volume you type in **Requests per day**.
- Type your team's real volume, say 10,000 a day.
- Move **Answer length** from 200 to 2,000 tokens: answers cost 5× more per token than prompts.
- With the long help article pasted 3,000 times, Claude Haiku's price note says the higher price applies: prompts
  over 100,000 tokens cost 5× more on that model.

> **Takeaway:** cost = tokens in × input price + tokens out × output price, times volume. Long answers and huge
> prompts are the usual surprises.

## Questions to take back to your team
1. What's our real volume, and how long are our prompts and answers, in tokens?
2. How much of our traffic isn't English, and did the estimate account for it?
3. Do we send the same long instructions or documents with every request? (Lab 4: caching makes that cheaper.)

*Prices come from Anthropic's documentation (December 2026) and change; check claude.com/pricing. Without an API
key the playground counts tokens with an open tokenizer, so Claude counts are estimates.*
