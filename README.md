# LLM Concepts Labs

Hands-on labs for the **26 LLM concepts** in the LLM Concepts decks (Beginners, Intermediate, Advanced): seven
Colab notebooks, one per step, and the **LLM Concepts Playground**, an app where you change one thing (the model,
the prompt, the text) and see everything that depends on it.

Every notebook opens with the concepts it covers, and every part is tagged with its concept number. Every playground
tab does the same.

| Lab | Step | Concepts | Status |
|---|---|---|---|
| 0 | Setup | | ✅ [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/00_setup.ipynb) |
| 1 | Choose the model | 16 Model selection · 19 Reasoning models · 20 Multimodal · 21 Open vs closed · 22 Free APIs | playground tab ready; notebook coming |
| 2 | Build the prompt | 7 System prompts · 6 Prompt engineering · 8 Few-shot · 18 Chain of thought | playground tab ready; notebook coming |
| 3 | Count & price it | 1 Tokenization · 13 Token estimation · 4 Context window · 12 Token pricing | ✅ [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/03_count_and_price.ipynb) |
| 4 | The model reads it | 2 Transformer · 3 Self-attention · 17 KV cache · 10 Prompt caching · 11 Cache-friendly order | coming |
| 5 | The model writes | 5 Temperature & top-p · 9 Structured outputs | coming |
| 6 | Check the answer | 14 Hallucinations · 15 Grounding with IDs | coming |
| 7 | Improve & customise | 25 Quantization · 23 LoRA · 24 QLoRA · 26 Distillation | coming |

## What answers

| Choice | Cost | Notes |
|---|---|---|
| Claude Haiku 5.5, Sonnet 5.5, Opus 5.5 | per token | Key: `ANTHROPIC_API_KEY`. Exact token counts and prices. |
| OpenAI (small, large) | per token | Key: `OPENAI_API_KEY`. Its tokenizer is public, so you also see its real token pieces. |
| Google Gemini (Flash-Lite, Pro) | per token | Key: `GEMINI_API_KEY`. Exact counts through the API. |
| xAI Grok (4.3, 4.7) | per token | Key: `XAI_API_KEY`. Exact counts through the API. |
| Qwen2.5 0.5B Instruct (open model) | free | Downloaded in Colab and run on its free GPU. Used where only an open model can show it: temperature, internals, fine-tuning. |
| Offline demo | free | **Not a model.** Fixed rules that react to your prompt, so every cell runs with no key and no GPU. Shows the direction of an effect, never real quality. |

**Keys:** save them in Colab's 🔑 Secrets under the names above, or don't: when you pick a model without a key,
the notebook asks for it (hidden input) and the playground opens its 🔑 panel. Keys typed in the playground stay in
your browser tab, in memory only. Press Enter / leave it empty to use the offline demo for that model.

**Model names and prices for OpenAI, Gemini and Grok are marked *unverified*:** they change often and couldn't be
checked when this was built. With a key, the playground's 🔑 panel lists the models your key can use and lets you
point each slot at the right ID; check prices on each provider's pricing page. Settings a model rejects (temperature
on reasoning models, for example) are dropped and retried, and the answer's notes say so.

Honest limits: Claude 5.5 models don't accept temperature or top-p (the playground says so when you set them), and
Claude reports token *counts*, never the pieces; the pieces you see come from an open tokenizer.

## The playground

```python
from llmlab.playground import launch
launch()        # in Colab: a public link you can share while the notebook runs
```

- **🆚 Compare A/B:** a model, system prompt, few-shot examples, JSON schema, temperature and effort on each side,
  with a shared message and documents. You see both answers, a table of everything that depends on the choice
  (tokens, price per answer and per month, speed, context window, images, thinking, accepted settings), and a word
  diff. Start from a ready-made experiment or write your own, and save it.
- **🔤 Tokens & cost:** type anything and see its tokens, real counts against the 4-characters estimate, the price on
  every model and how much of each context window it fills. Train your own tiny tokenizer.
- **Manager view** hides token IDs and engineering settings. Guides for managers: `docs/guides/`.

## Layout

```
llmlab/            concepts (the 26 and their labs), models, tokens, providers, the offline demo, presets,
                   checks for the exercises, and the playground
notebooks/         learner notebooks (with ✏️ TODOs) and solutions/
tools/             build_notebooks.py (notebooks are built from tools/nblabs/), run_notebooks.py
docs/guides/       15-minute guides for managers (Labs 1, 2, 3, 6)
tests/
```

On a laptop: `pip install -r requirements-dev.txt` (add `requirements-gpu.txt` for the open model), then
`pytest -q` and `python tools/run_notebooks.py`.

PowerCo, Asha and every customer here are fictional. Prices are from Anthropic's documentation in December 2026
and change: check https://claude.com/pricing.
