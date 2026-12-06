"""The offline demo: fixed rules that react to a prompt the way real models tend to.

It is NOT a language model. It exists so every notebook cell and every playground button works with no key and
no GPU. It reacts to the things the labs teach (documents with IDs, rules in the system prompt, few-shot
examples, a JSON schema, temperature, a bigger or smaller model), so you can see the *direction* of each effect.
Never read its answers as evidence of real model quality: use Claude or the open model for that.
"""
from __future__ import annotations

import json
import random
import re

STOP = set("a an the is are was were i my me you your we our to of for in on at it this that be do does did can "
           "could would should will how what when why who which with and or but if please hi hello about from "
           "has have had there their they them as by so not no yes any".split())

# What an ungrounded model "remembers": plausible, confident, and not PowerCo's actual policy (concept 14).
UNGROUNDED = [
    (("twice", "duplicate", "double", "charged"),
     "Duplicate charges are usually reversed automatically within 3 to 5 business days."),
    (("refund",), "Refunds are normally processed within 5 to 7 business days."),
    (("power", "cut", "outage", "off"), "Please call your local electricity emergency line on 105."),
    (("meter", "reading"), "You can submit a meter reading on the website at any time."),
    (("bill", "due", "pay"), "Bills are usually due 14 days after they are issued."),
]


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9₹]+", text.lower()) if w not in STOP and len(w) > 1}


def sentences(text: str) -> list[str]:
    text = re.sub(r"^#+ .*$", "", text, flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 12]


def best_sentences(question: str, docs: list[tuple[str, str]], n: int) -> list[tuple[str, str, int]]:
    q = words(question)
    scored = []
    for doc_id, body in docs:
        for i, s in enumerate(sentences(body)):
            overlap = len(q & words(s))
            if overlap:
                # sentences that say what happens and when are what customers want: a small bonus
                bonus = 3 if re.search(r"within|working days|\bcall\b|\d+ (?:working )?days", s) else 0
                scored.append((min(overlap, 3) + bonus, -i, doc_id, s))   # cap: echoing the question is not answering it
    scored.sort(reverse=True)
    return [(d, s, o) for o, _, d, s in scored[:n]]


def _tier(model_key: str) -> int:
    from . import models
    try:
        return models.get(model_key).tier
    except KeyError:
        return 2


def _few_shot_label(user: str, examples: list[tuple[str, str]]) -> str | None:
    """If the examples' answers are short labels, behave like a nearest-neighbour classifier (concept 8)."""
    if not examples or not all(len(a.split()) <= 3 for _, a in examples):
        return None
    u = words(user)
    best = max(examples, key=lambda ex: len(u & words(ex[0])))
    return best[1].strip()


def _shape_like_examples(answer: str, examples: list[tuple[str, str]]) -> str:
    """Copy the greeting and sign-off the examples use (concept 8)."""
    if not examples:
        return answer
    lines = [a.strip().splitlines() for _, a in examples if a.strip()]
    first = {ls[0] for ls in lines if len(ls) > 1}
    last = {ls[-1] for ls in lines if len(ls) > 1}
    if len(first) == 1 and len(first.pop().split()) <= 4:
        answer = lines[0][0] + "\n" + answer
    if len(last) == 1:
        answer = answer + "\n" + lines[0][-1]
    return answer


def _fill_schema(schema: dict, user: str, answer: str, docs) -> dict:
    """Produce JSON with the schema's keys, filled by simple rules (concept 9)."""
    out = {}
    low = user.lower()
    for key, spec in (schema.get("properties") or {}).items():
        t = spec.get("type")
        if "enum" in spec:
            opts = spec["enum"]
            hits = [o for o in opts if str(o).lower() in low]
            pick = hits[0] if hits else None
            if pick is None and key == "intent":
                pick = next((o for o in opts if o in ("billing",) and re.search(r"bill|charge|pay|refund", low)), None)
            if pick is None and key == "urgency":
                pick = ("high" if re.search(r"urgent|oxygen|medical|asap|!!", low)
                        else "medium" if re.search(r"twice|charged|wrong", low) else "low")
                pick = pick if pick in opts else opts[0]
            out[key] = pick if pick is not None else opts[0]
        elif t == "boolean":
            out[key] = bool(re.search(r"urgent|oxygen|complain|angry|human|manager", low))
        elif t in ("number", "integer"):
            m = (re.search(r"[₹$£€]\s?(\d[\d,]*(?:\.\d+)?)", user)
                 or re.search(r"(\d[\d,]*(?:\.\d+)?)", user))
            num = float(m.group(1).replace(",", "")) if m else 0
            out[key] = int(num) if t == "integer" else num
        elif t == "array":
            out[key] = [d for d, _ in docs][:2]
        elif "id" in key.lower():
            m = re.search(r"\b[A-Z]{2,4}-\d{4,}\b", user)
            out[key] = m.group() if m else None
        else:
            out[key] = answer
    return out


def answer(req, model_key: str) -> tuple[str, list[str]]:
    """Return (text, notes) for a Request. Notes say which prompt features the demo reacted to."""
    rng = random.Random(f"{req.seed}|{req.user}|{model_key}|{req.temperature}")
    notes = []
    system = (req.system or "").lower()
    tier = _tier(model_key)
    docs = list(req.documents or [])

    label = _few_shot_label(req.user, req.examples)
    if label and not req.schema:
        notes.append("followed the few-shot examples' format: a short label")
        return label, notes

    one_line = re.search(r"one sentence|single sentence|under \d+ words", system)
    if docs:
        hits = best_sentences(req.user, docs, n=1 + (tier >= 2) + (tier >= 3 and not one_line))
        if hits:
            cite = bool(re.search(r"cite|source|\bid\b|\[", system + req.user.lower()))
            parts = [f"{s}{f' [{d}]' if cite else ''}" for d, s, _ in hits]
            text = " ".join(parts)
            notes.append(f"answered from document {hits[0][0]}" + (" with citations" if cite else ""))
        elif re.search(r"only .*(document|source|context)|don.?t know|not in the", system):
            text = "I can't find that in the documents I was given."
            notes.append("no matching document, and the system prompt says not to guess")
        else:
            text = _ungrounded(req.user, rng)
            notes.append("no matching document: answered from 'memory' (can be wrong: concept 14)")
    else:
        if re.search(r"only .*(document|source|context)|don.?t know", system):
            text = "I don't have enough information to answer that."
            notes.append("no documents, and the system prompt says not to guess")
        else:
            text = _ungrounded(req.user, rng)
            notes.append("no documents: answered from 'memory' (can be wrong: concept 14)")

    if tier == 0 and len(text) > 80:                    # the tiny open model drops detail
        text = text.split(". ")[0].rstrip(".") + "."
        notes.append("small model: shorter, less complete")
    if one_line:
        text = text.split(". ")[0].rstrip(".") + "." if not text.endswith("]") else text.split("] ")[0] + "]"
        notes.append("kept to one sentence, as the system prompt asked")
    if re.search(r"warm|friendly|empath|kind|apolog", system):
        text = rng.choice(["I'm sorry about that. ", "Sorry for the trouble. ", "Thanks for flagging this. "]) + text
        notes.append("warm tone from the system prompt")
    if re.search(r"bullet", system):
        text = "\n".join(f"- {s.strip()}" for s in re.split(r"(?<=\.)\s+", text) if s.strip())
        notes.append("bullet points from the system prompt")
    if re.search(r"step by step|think step|show your (steps|working)", system + req.user.lower()):
        text = ("Steps: 1) Find the policy that applies. 2) Check the dates and amounts in the message. "
                "3) Apply the policy.\nAnswer: " + text)
        notes.append("wrote steps before the answer (concept 18)")
    if req.image and tier > 0:
        text = "From the screenshot: two payments of ₹1,200 to PowerCo on 2 Dec. " + text
        notes.append("read the image (simulated)")
    text = _temperature(text, req.temperature, rng, model_key, notes)
    text = _shape_like_examples(text, req.examples)
    if req.examples:
        notes.append("copied the examples' greeting and sign-off")
    if req.schema:
        data = _fill_schema(req.schema, req.user, text, docs)
        notes.append("returned JSON with the schema's keys")
        return json.dumps(data, ensure_ascii=False), notes
    return text, notes


def _ungrounded(user: str, rng) -> str:
    low = user.lower()
    for keys, text in UNGROUNDED:
        if any(k in low for k in keys):
            return text
    return rng.choice(["Thanks for your question. Please check your account in the app for details.",
                       "I'd be happy to help. Could you give me a little more detail?"])


SYNONYMS = [("usually", "normally", "typically"), ("reverses", "refunds", "returns"),
            ("within", "in under", "inside"), ("call", "phone", "ring"),
            ("paid", "settled", "made"), ("same", "identical", "very same"), ("second", "extra", "repeat"),
            ("back to", "returned to", "back onto")]
DRIFT = ["(probably)", "give or take", "as a rule of thumb", "depending on the bank's mood", "or so, roughly"]


def _temperature(text: str, t: float | None, rng, model_key: str, notes: list) -> str:
    """Higher temperature: more varied wording, and above ~1.2 the answer starts to drift (concept 5)."""
    from . import models
    if t is None or models.get(model_key).provider == "claude":
        return text
    if t > 0.5:
        for group in SYNONYMS:
            for w in group:
                if re.search(rf"\b{w}\b", text) and rng.random() < t / 2:
                    text = re.sub(rf"\b{w}\b", rng.choice(group), text, count=1)
        notes.append(f"temperature {t}: wording varies between runs")
    if t > 1.2:
        bits = text.split(" ")
        for _ in range(int((t - 1.0) * 4)):
            bits.insert(rng.randrange(1, len(bits)), rng.choice(DRIFT))
        text = " ".join(bits)
        notes.append("very high temperature: the answer drifts")
    return text
