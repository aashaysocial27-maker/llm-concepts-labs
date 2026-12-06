"""Send one request to Claude, to the small open model, or to the offline demo, and measure it.

    from llmlab.providers import Request, run
    req = Request(system="You are PowerCo's support assistant.", user="I was charged twice.")
    r = run("haiku", req)
    r.text, r.input_tokens, r.output_tokens, r.cost_usd, r.latency_s, r.notes

Every part of a request is a field you can fill by hand: system prompt, few-shot examples, the user's
message, documents with IDs, a JSON schema, an image, temperature, top-p, effort and max tokens.
`build_messages` shows exactly what is sent, so nothing is hidden.

Fallbacks keep every cell running: no Claude key -> offline demo; the open model not loaded -> offline demo.
The result's `provider` and `notes` always say what actually answered.
"""
from __future__ import annotations

import base64
import copy
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import models, sim, tokens


@dataclass
class Request:
    user: str
    system: str = ""
    examples: list = field(default_factory=list)      # [(user, assistant), ...] few-shot pairs
    documents: list = field(default_factory=list)     # [(id, text), ...] sources the answer may use
    schema: dict | None = None                        # JSON schema for a structured answer
    image: str | None = None                          # path to a PNG/JPEG
    temperature: float | None = None                  # open model only; Claude 5.5 models don't accept it
    top_p: float | None = None                        # open model only
    effort: str | None = None                         # Claude only: low | medium | high | xhigh | max
    max_tokens: int = 1500                            # Claude's thinking counts towards this
    seed: int = 0

    def copy(self, **changes) -> "Request":
        r = copy.deepcopy(self)
        for k, v in changes.items():
            setattr(r, k, v)
        return r


@dataclass
class Result:
    text: str
    model: str                     # the model key asked for
    provider: str                  # what actually answered: claude | local | offline
    input_tokens: int
    output_tokens: int
    tokens_exact: bool             # False: counted with an open tokenizer, not the model's own
    latency_s: float
    latency_simulated: bool
    cost_usd: float
    notes: list = field(default_factory=list)
    data: dict | None = None       # parsed JSON when a schema was given
    sent: dict | None = None       # the request as sent

    def as_dict(self):
        return asdict(self)


def user_content(req: Request) -> str:
    """The user turn: documents first (each with its ID), then the message."""
    if not req.documents:
        return req.user
    docs = "\n".join(f'<document id="{d}">\n{t.strip()}\n</document>' for d, t in req.documents)
    return f"<documents>\n{docs}\n</documents>\n\n{req.user}"


def build_messages(req: Request) -> dict:
    """The request as the API sees it: a system prompt, few-shot turns, then the user's turn."""
    msgs = []
    for u, a in req.examples:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": user_content(req)})
    out = {"system": req.system, "messages": msgs, "max_tokens": req.max_tokens}
    if req.schema:
        out["output_config"] = {"format": {"type": "json_schema", "schema": req.schema}}
    if req.image:
        out["image"] = req.image
    return out


def prompt_text(req: Request) -> str:
    """Everything the model reads, as one string (used for counting with an open tokenizer)."""
    sent = build_messages(req)
    parts = [sent["system"]] + [m["content"] for m in sent["messages"]]
    if req.schema:
        parts.append(json.dumps(req.schema))
    return "\n\n".join(p for p in parts if p)


# ------------------------------------------------------------------ the open model
_OPEN = {}


def load_open_model(model_id: str = tokens.OPEN_TOKENIZER_ID) -> str:
    """Download and load the small open model (about 1 GB). Best on a GPU: in Colab, Runtime > Change runtime
    type > T4 GPU. Returns a one-line status. Safe to call twice."""
    if "model" in _OPEN:
        return f"Open model ready on {_OPEN['device']}."
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        return "Open model not available: install torch and transformers (Colab has both). Using the offline demo."
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
        model.eval()
        _OPEN.update(model=model, tok=tok, device=device, id=model_id)
        warn = "" if device == "cuda" else " (CPU: expect 10-30 s per answer; a GPU runtime is much faster)"
        return f"Open model {model_id} loaded on {device}{warn}."
    except Exception as e:
        return f"Open model could not be loaded ({type(e).__name__}: {str(e)[:120]}). Using the offline demo."


def open_model_ready() -> bool:
    return "model" in _OPEN


def _run_open(req: Request) -> Result:
    import torch
    tok, model = _OPEN["tok"], _OPEN["model"]
    system = req.system
    notes = []
    if req.schema:
        system = (system + "\n\nReply with JSON only, matching this schema:\n" + json.dumps(req.schema)).strip()
        notes.append("schema added to the prompt: a small open model has no enforced JSON mode")
    if req.image:
        notes.append("this model can't read images: the image was not sent")
    if req.effort:
        notes.append("effort is a Claude setting: ignored")
    msgs = [{"role": "system", "content": system}] if system else []
    for u, a in req.examples:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": user_content(req)})
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(_OPEN["device"])
    sample = bool(req.temperature) and req.temperature > 0
    kw = dict(max_new_tokens=req.max_tokens, do_sample=sample, pad_token_id=tok.eos_token_id)
    if sample:
        kw.update(temperature=req.temperature, top_p=req.top_p or 1.0)
        torch.manual_seed(req.seed)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(ids, **kw)
    latency = time.time() - t0
    new = out[0][ids.shape[1]:]
    text = tok.decode(new, skip_special_tokens=True).strip()
    data = _parse_json(text) if req.schema else None
    if req.schema and data is None:
        notes.append("the answer is not valid JSON")
    return Result(text, "open", "local", int(ids.shape[1]), int(len(new)), True, latency, False, 0.0, notes, data,
                  {"messages": msgs})


def _parse_json(text: str):
    t = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(t)
    except ValueError:
        return None


# ------------------------------------------------------------------ Claude
def _claude_payload(req: Request, card: models.ModelCard) -> dict:
    content = user_content(req)
    if req.image:
        data = base64.standard_b64encode(Path(req.image).read_bytes()).decode()
        media = "image/png" if req.image.lower().endswith(".png") else "image/jpeg"
        content = [{"type": "image", "source": {"type": "base64", "media_type": media, "data": data}},
                   {"type": "text", "text": content}]
    msgs = []
    for u, a in req.examples:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": content})
    kw = {"model": card.model_id, "max_tokens": req.max_tokens, "messages": msgs}
    if req.system:
        kw["system"] = req.system
    cfg = {}
    if req.effort:
        cfg["effort"] = req.effort
    if req.schema:
        cfg["format"] = {"type": "json_schema", "schema": req.schema}
    if cfg:
        kw["output_config"] = cfg
    return kw


def _run_claude(req: Request, card: models.ModelCard) -> Result:
    import anthropic
    notes = []
    if req.temperature is not None or req.top_p is not None:
        notes.append(f"{card.label.split(' (')[0]} doesn't accept temperature or top-p: not sent")
    kw = _claude_payload(req, card)
    t0 = time.time()
    r = anthropic.Anthropic().messages.create(**kw)
    latency = time.time() - t0
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
    if r.stop_reason == "max_tokens":
        notes.append("stopped at max tokens: the answer is cut off")
    if r.stop_reason == "refusal":
        notes.append("the model declined to answer")
    visible = tokens.estimate(text)
    if r.usage.output_tokens > 2 * visible + 20:
        notes.append(f"{r.usage.output_tokens} output tokens for about {visible} visible ones: "
                     "the rest is thinking you pay for but don't see (concept 19)")
    data = _parse_json(text) if req.schema else None
    cost = card.price(r.usage.input_tokens, r.usage.output_tokens)
    sent = {k: v for k, v in kw.items() if k != "messages"} | {"messages": build_messages(req)["messages"]}
    return Result(text, card.key, "claude", r.usage.input_tokens, r.usage.output_tokens, True, latency, False,
                  cost, notes, data, sent)


# ------------------------------------------------------------------ offline demo
SIM_SPEED = {"haiku": (0.5, 250), "sonnet": (1.2, 120), "opus": (3.0, 70), "open": (0.2, 60),
             "offline": (0.0, 1000)}   # (seconds before the first token, tokens per second): rough, illustrative


def _run_offline(req: Request, key: str, why: str | None = None) -> Result:
    card = models.get(key)
    text, notes = sim.answer(req, key)
    tok = tokens.open_tokenizer()
    tin, tout = tok.count(prompt_text(req)), tok.count(text)
    if key == "opus" or (key in ("haiku", "sonnet") and req.effort in ("high", "xhigh", "max")):
        thinking = {"opus": 180}.get(key, 120) * (2 if req.effort in ("xhigh", "max") else 1)
        tout += thinking
        notes.append(f"thought before answering: about {thinking} extra output tokens you pay for but don't see "
                     "(simulated; concept 19)")
    first, tps = SIM_SPEED.get(key, (0.5, 100))
    latency = first + tout / tps
    if key in models.CLAUDE:
        if req.temperature is not None or req.top_p is not None:
            notes.append(f"{card.label.split(' (')[0]} doesn't accept temperature or top-p: not sent")
        cost = card.price(tin, tout)
    else:
        cost = 0.0
    if req.image and not card.images:
        notes.append("this model can't read images: the image was not sent")
    head = "offline demo: simulated answer" + (f" ({why})" if why else "")
    data = json.loads(text) if req.schema else None
    return Result(text, key, "offline", tin, tout, False, latency, True, cost, [head] + notes, data,
                  build_messages(req))


def run(model_key: str, req: Request) -> Result:
    """Answer one request with the chosen model, falling back to the offline demo when it can't run."""
    card = models.get(model_key)
    if card.provider == "claude":
        if not tokens.has_claude_key():
            return _run_offline(req, card.key, "no Claude API key")
        try:
            return _run_claude(req, card)
        except Exception as e:
            return _run_offline(req, card.key, f"Claude call failed: {type(e).__name__}")
    if card.provider == "local":
        if not open_model_ready():
            return _run_offline(req, card.key, "open model not loaded")
        try:
            return _run_open(req)
        except Exception as e:
            return _run_offline(req, card.key, f"open model failed: {type(e).__name__}")
    return _run_offline(req, "offline")


def mode() -> str:
    """One line: what will answer right now."""
    claude = "Claude (your key)" if tokens.has_claude_key() else "no Claude key: Claude choices use the offline demo"
    opn = "open model loaded" if open_model_ready() else "open model not loaded"
    return f"{claude} · {opn}"


def env_note() -> str:
    return os.environ.get("LLMLAB_NOTE", "")
