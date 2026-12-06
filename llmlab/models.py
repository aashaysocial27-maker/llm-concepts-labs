"""The models the labs compare, and everything that depends on which one you pick.

Change the model and these change with it: price per token, context window, longest answer, whether it reads
images, whether it reasons before answering, which knobs it accepts, where it runs and how fast it is.

Prices are per million tokens, from Anthropic's model documentation in December 2026, for prompts of
100K tokens or fewer. Prices change: check https://claude.com/pricing before quoting them.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelCard:
    key: str                      # short name used across the labs
    label: str                    # what the UI shows
    provider: str                 # "claude" | "local" | "offline"
    model_id: str
    weights: str                  # "closed (API only)" or "open (download and run)"
    price_in: float               # USD per million input tokens
    price_out: float              # USD per million output tokens
    context_window: int           # tokens in + out, one request
    max_output: int               # longest answer, in tokens
    images: bool
    reasoning: str                # how it thinks before answering
    knobs: str                    # which generation settings it accepts
    runs_on: str
    speed: str                    # rough, for the UI; measured latency is shown next to it
    long_prompt_price: tuple | None = None   # (threshold tokens, price_in, price_out) above it
    cache_read: float | None = None          # USD per million cached input tokens
    notes: list = field(default_factory=list)

    def price(self, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
        """USD for one request. Cached tokens are input tokens read from the prompt cache."""
        p_in, p_out = self.price_in, self.price_out
        if self.long_prompt_price and input_tokens + cached_tokens > self.long_prompt_price[0]:
            _, p_in, p_out = self.long_prompt_price
        cache_rate = self.cache_read if self.cache_read is not None else p_in * 0.1   # the decks' 0.1x
        return (input_tokens * p_in + cached_tokens * cache_rate + output_tokens * p_out) / 1_000_000


MODELS: dict[str, ModelCard] = {
    "haiku": ModelCard(
        "haiku", "Claude Haiku 5.5 (fast, cheapest Claude)", "claude", "claude-haiku-5-5",
        "closed (API only)", 0.10, 0.50, 1_000_000, 128_000, True,
        "Adaptive thinking, on by default; effort low to max", "effort (no temperature or top-p)",
        "Anthropic's servers, through the API", "fastest Claude",
        long_prompt_price=(100_000, 0.50, 2.50),
        notes=["Its tokenizer counts the same text as about 30% more tokens than Claude Haiku 4.5."]),
    "sonnet": ModelCard(
        "sonnet", "Claude Sonnet 5.5 (balanced)", "claude", "claude-sonnet-5-5",
        "closed (API only)", 2.00, 10.00, 1_000_000, 128_000, True,
        "Adaptive thinking, on by default; effort low to max", "effort (no temperature or top-p)",
        "Anthropic's servers, through the API", "medium", cache_read=0.10),
    "opus": ModelCard(
        "opus", "Claude Opus 5.5 (most capable)", "claude", "claude-opus-5-5",
        "closed (API only)", 4.00, 20.00, 1_000_000, 128_000, True,
        "Always thinks first; effort controls how much (default medium)", "effort (no temperature or top-p)",
        "Anthropic's servers, through the API", "slower: thinks before answering", cache_read=0.20),
    "open": ModelCard(
        "open", "Qwen2.5 0.5B Instruct (small open model)", "local", "Qwen/Qwen2.5-0.5B-Instruct",
        "open (download and run, Apache 2.0)", 0.0, 0.0, 32_768, 8_192, False,
        "None: answers straight away", "temperature, top-p, max tokens",
        "your own GPU (Colab's free T4 works)", "fast on a GPU, slow on a CPU",
        notes=["No per-token price, but you pay for the GPU and you run it yourself.",
               "Half a billion parameters: fine for demos, much weaker than any Claude model."]),
    "offline": ModelCard(
        "offline", "Offline demo (simulated, free)", "offline", "offline-demo",
        "not a model", 0.0, 0.0, 32_768, 4_096, True,
        "Simulated", "everything (it only pretends)", "this notebook, no network",
        "instant",
        notes=["Not a language model: fixed rules that react to your prompt so every cell runs with no key. "
               "Its answers show the direction of an effect, never real quality."]),
}

CLAUDE = ["haiku", "sonnet", "opus"]


def get(key: str) -> ModelCard:
    if key in MODELS:
        return MODELS[key]
    for m in MODELS.values():                       # also accept a label or a model id
        if key in (m.label, m.model_id):
            return m
    raise KeyError(f"unknown model {key!r}; choose one of {list(MODELS)}")


def choices() -> list[tuple[str, str]]:
    """(label, key) pairs for a dropdown."""
    return [(m.label, m.key) for m in MODELS.values()]


def facts(key: str, input_tokens: int = 0, output_tokens: int = 0, per_day: int = 1000) -> dict:
    """Everything that changes when you switch model, as plain words for a table."""
    m = get(key)
    cost = m.price(input_tokens, output_tokens)
    return {
        "Model": m.label,
        "Weights": m.weights,
        "Runs on": m.runs_on,
        "Price per million tokens (in / out)": ("no per-token price" if m.provider != "claude"
                                                else f"${m.price_in:g} / ${m.price_out:g}"),
        "This answer costs": _usd(cost),
        f"{per_day:,} answers a day cost (30 days)": _usd(cost * per_day * 30),
        "Context window": f"{m.context_window:,} tokens",
        "Longest answer": f"{m.max_output:,} tokens",
        "Reads images": "yes" if m.images else "no",
        "Thinks before answering": m.reasoning,
        "Settings it accepts": m.knobs,
        "Speed": m.speed,
    }


def _usd(x: float) -> str:
    if x == 0:
        return "$0"
    if x < 0.01:
        return f"${x:.5f}"
    return f"${x:,.2f}"


usd = _usd
