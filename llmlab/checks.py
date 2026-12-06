"""Checks for the lab exercises. Each prints ✅ or ❌ with a hint, and returns the function to use next:
yours if it passed, else the reference one, so "Run all" always works and later cells still teach.
"""
from __future__ import annotations

import math

from . import models, tokens


def _ok(msg):
    print("✅", msg)


def _fail(msg, hint):
    print("❌", msg)
    print("   Hint:", hint)
    print("   Using the reference version so the rest of the notebook runs.")


def _safe(fn, *a):
    try:
        return fn(*a), None
    except NotImplementedError:
        return None, "not written yet (it raises NotImplementedError)"
    except Exception as e:  # show learners their error without stopping the notebook
        return None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ Lab 3 reference answers
def ref_tokens_per_word(tok, texts):
    t = sum(tok.count(x) for x in texts)
    w = sum(len(x.split()) for x in texts)
    return t / max(w, 1)


def ref_estimate_error(text, tok):
    real = tok.count(text)
    return (tokens.estimate(text) - real) / max(real, 1)


def ref_calibrate(tok, texts):
    ascii_chars = sum(sum(c.isascii() for c in t) for t in texts)
    return ascii_chars / max(sum(tok.count(t) for t in texts), 1)


def ref_better_estimate(text, chars_per_token=4.0, tokens_per_other_char=1.0):
    ascii_chars = sum(c.isascii() for c in text)
    other = len(text) - ascii_chars
    return max(1, math.ceil(ascii_chars / chars_per_token + other * tokens_per_other_char)) if text else 0


def ref_fits(model_key, prompt_tokens, max_output):
    return prompt_tokens + max_output <= models.get(model_key).context_window


def ref_trim_history(messages, budget, count):
    """Keep the first message (the system prompt) and as many of the newest messages as fit in the budget."""
    if not messages:
        return []
    first, rest = messages[0], messages[1:]
    used = count(first)
    kept = []
    for m in reversed(rest):
        c = count(m)
        if used + c > budget:
            break
        kept.append(m)
        used += c
    return [first] + kept[::-1]


def ref_cost(model_key, input_tokens, output_tokens):
    card = models.get(model_key)
    p_in, p_out = card.price_in, card.price_out
    if card.long_prompt_price and input_tokens > card.long_prompt_price[0]:
        _, p_in, p_out = card.long_prompt_price
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000


def ref_monthly_cost(model_key, input_tokens, output_tokens, per_day, days=30):
    return ref_cost(model_key, input_tokens, output_tokens) * per_day * days


# ------------------------------------------------------------------ Lab 3 checks
def check_tokens_per_word(fn, tok_small, tok_big, texts):
    a, err = _safe(fn, tok_small, texts)
    b, err2 = _safe(fn, tok_big, texts)
    if err or err2:
        _fail(f"tokens_per_word: {err or err2}", "count tokens over all texts, divide by the number of words")
        return ref_tokens_per_word
    want_a = ref_tokens_per_word(tok_small, texts)
    if not isinstance(a, (int, float)) or abs(a - want_a) > 0.01:
        _fail(f"tokens_per_word gave {a!r}, expected about {want_a:.2f}",
              "sum tok.count(t) over the texts, and divide by the total of len(t.split())")
        return ref_tokens_per_word
    _ok(f"tokens_per_word: {a:.2f} with the small vocabulary, {b:.2f} with the big one. "
        "A bigger vocabulary means fewer, longer tokens.")
    return fn


def check_estimate_error(fn, tok):
    cases = list(tokens.SAMPLES.values())
    got, err = _safe(lambda: [fn(t, tok) for t in cases])
    if err:
        _fail(f"estimate_error: {err}", "(estimate - real) / real, where real = tok.count(text)")
        return ref_estimate_error
    want = [ref_estimate_error(t, tok) for t in cases]
    if any(abs(g - w) > 0.01 for g, w in zip(got, want)):
        _fail("estimate_error doesn't match (estimate - real) / real",
              "negative means the estimate is too low; use tokens.estimate(text) for the estimate")
        return ref_estimate_error
    _ok("estimate_error works. Look at which texts the 4-characters rule gets most wrong.")
    return fn


def check_better_estimate(fn, tok, chars_per_token, tokens_per_other_char):
    cases = list(tokens.SAMPLES.values())
    got, err = _safe(lambda: [fn(t, chars_per_token, tokens_per_other_char) for t in cases])
    if err:
        _fail(f"better_estimate: {err}", "count ASCII and other characters separately")
        return ref_better_estimate

    def mae(values):
        return sum(abs(v - tok.count(t)) / tok.count(t) for v, t in zip(values, cases)) / len(cases)

    base, mine = mae([tokens.estimate(t) for t in cases]), mae(got)
    if mine >= base:
        _fail(f"better_estimate is off by {mine:.0%} on average; the 4-characters rule is off by {base:.0%}",
              "ASCII characters / chars_per_token, plus other characters * tokens_per_other_char")
        return ref_better_estimate
    _ok(f"better_estimate is off by {mine:.0%} on average, against {base:.0%} for the 4-characters rule.")
    return fn


def check_fits(fn):
    cases = [("haiku", 900_000, 100_000, True), ("haiku", 950_000, 100_000, False), ("open", 30_000, 2_000, True),
             ("open", 31_000, 2_000, False), ("opus", 0, 128_000, True)]
    for m, p, o, want in cases:
        got, err = _safe(fn, m, p, o)
        if err or got != want:
            _fail(f"fits({m!r}, {p:,}, {o:,}) gave {err or got}, expected {want}",
                  "the prompt AND the answer must fit: prompt_tokens + max_output <= context_window")
            return ref_fits
    _ok("fits: the prompt and the longest answer must both fit in the window.")
    return fn


def check_trim_history(fn):
    count = len   # each message's "tokens" = its length, to keep the check simple
    msgs = ["SYSTEM", "u1....", "a1....", "u2....", "a2....", "u3"]
    cases = [(100, msgs), (6 + 6 + 2, ["SYSTEM", "a2....", "u3"]), (6 + 2, ["SYSTEM", "u3"]), (6, ["SYSTEM"])]
    for budget, want in cases:
        got, err = _safe(fn, list(msgs), budget, count)
        if err or got != want:
            _fail(f"trim_history(budget={budget}) gave {err or got}, expected {want}",
                  "always keep messages[0]; then walk from the newest message backwards while it still fits")
            return ref_trim_history
    _ok("trim_history keeps the system prompt and the newest turns that fit.")
    return fn


def check_cost(fn):
    cases = [("haiku", 1_000, 200), ("opus", 1_000, 200), ("sonnet", 50_000, 2_000), ("haiku", 150_000, 1_000),
             ("open", 10_000, 500)]
    for m, i, o in cases:
        got, err = _safe(fn, m, i, o)
        want = ref_cost(m, i, o)
        if err or not isinstance(got, (int, float)) or abs(got - want) > 1e-9:
            hint = ("prices are per MILLION tokens: (in * price_in + out * price_out) / 1_000_000"
                    if m != "haiku" or i <= 100_000 else
                    "Haiku charges more above 100K prompt tokens: see card.long_prompt_price")
            _fail(f"cost({m!r}, {i:,}, {o:,}) gave {err or got}, expected {want:.6f}", hint)
            return ref_cost
    _ok("cost is right, including Haiku's higher price for prompts over 100K tokens.")
    return fn
