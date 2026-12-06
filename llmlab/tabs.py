"""Playground tabs for Labs 1-2 (test set), 4, 5, 6 and 7. Each tab has a pure function (testable without a
browser) and a builder that lays it out in Gradio. playground.build_ui() calls the builders.
"""
from __future__ import annotations

import html
import json

import pandas as pd

from . import concepts, evals, models, presets, prompts


# ------------------------------------------------------------------ 🏁 Test set (Labs 1-2)
def testset_view(what, picked, version, custom_system, effort, pass_mark, per_day, view, session=None):
    """Run the golden set. 'Models' compares models on one prompt; 'Prompt versions' one model on every version."""
    from . import choose
    pass_mark = float(pass_mark) / 100
    effort = None if effort in (None, "default") else effort
    reports = []
    if what == "Prompt versions (Lab 2)":
        model_key = (picked or ["haiku"])[0]
        for name, v in prompts.VERSIONS.items():
            rep = evals.run_set(model_key, system=v["system"], examples=v["examples"], effort=effort, session=session)
            rep["label"] = f"{name}: {v['changed']}"
            reports.append(rep)
    else:
        system = custom_system if version == "Your own (below)" else prompts.VERSIONS[version]["system"]
        examples = [] if version == "Your own (below)" else prompts.VERSIONS[version]["examples"]
        for m in picked or []:
            rep = evals.run_set(m, system=system, examples=examples, effort=effort, session=session)
            rep["label"] = models.get(m).label
            reports.append(rep)
    if not reports:
        return "Pick at least one model.", None, None
    rows = []
    for r in reports:
        row = evals.summary_row(r)
        row["Model"] = r["label"]
        row["Passes"] = "✅" if r["accuracy"] >= pass_mark else "—"
        row["Per month"] = models.usd(r["cost_per_answer"] * int(per_day) * 30)
        rows.append(row)
    table = pd.DataFrame(rows)
    misses = pd.DataFrame([{"Run": r["label"][:40], "Question": x["id"], "Hard": "yes" if x["hard"] else "",
                            "Should say 'don't know'": "" if x["answerable"] else "yes", "Answer": x["answer"][:200]}
                           for r in reports for x in r["rows"] if not x["correct"]])
    if view == "Manager view":
        table = table.drop(columns=["Answered by"], errors="ignore")
    if what == "Prompt versions (Lab 2)":
        best = next((r for r in reports if r["accuracy"] >= pass_mark), None)
        head = (f"**First prompt version that passes {pass_mark:.0%}:** {best['label'].split(':')[0]}"
                if best else f"**No prompt version passes {pass_mark:.0%}** with this model: try a bigger model.")
    else:
        pick = choose.cheapest_that_passes(reports, pass_mark)
        head = (f"**Cheapest model that passes {pass_mark:.0%}:** {models.get(pick).label} "
                f"({models.usd(next(r for r in reports if r['model'] == pick)['cost_per_answer'] * int(per_day) * 30)} "
                f"a month at {int(per_day):,} answers a day)" if pick else
                f"**Nothing passes {pass_mark:.0%}.** Improve the prompt (Prompt versions), or lower the mark if "
                "wrong answers are cheap for this job.")
    if any("offline" in r["providers"] for r in reports):
        head += ("\n\n<sub>Some answers came from the offline demo (no key or model): it shows how to read this "
                 "table, not which model is better.</sub>")
    return head, table, misses


def build_testset_tab(gr, view, session):
    with gr.Tab("🏁 Test set (Labs 1–2)"):
        gr.HTML(concepts.banner(1, [16, 19], where="this tab") + concepts.banner(2, where="this tab"))
        gr.Markdown(f"Run all **{len(evals.GOLDEN)} PowerCo questions with known answers** "
                    f"({sum(not g['answerable'] for g in evals.GOLDEN)} that the articles *don't* answer: a good "
                    "model says it doesn't know). Compare **models** on one prompt (Lab 1), or **prompt versions** "
                    "on one model (Lab 2). Each run makes one call per question.")
        with gr.Row():
            what = gr.Radio(["Models (Lab 1)", "Prompt versions (Lab 2)"], value="Models (Lab 1)", label="Compare")
            pass_mark = gr.Slider(50, 100, 90, step=5, label="Pass mark: % correct needed (a business decision)")
            per_day = gr.Number(1000, label="Answers per day", precision=0)
        picked = gr.CheckboxGroup([c for c in models.choices() if c[1] != "offline"],
                                  value=["haiku", "sonnet", "opus", "open"],
                                  label="Models (for Prompt versions, the first one ticked is used)")
        with gr.Row():
            version = gr.Dropdown(list(prompts.VERSIONS) + ["Your own (below)"], value="v2 · Rules",
                                  label="Prompt (for Models)")
            effort = gr.Dropdown(["default", "low", "medium", "high", "max"], value="default",
                                 label="Effort / thinking (concept 19)")
        custom = gr.Textbox(presets.POWERCO_SYSTEM, lines=4, label="Your own system prompt (choose 'Your own')")
        go = gr.Button("▶ Run the test set", variant="primary")
        head = gr.Markdown()
        table = gr.Dataframe(label="Results", wrap=True)
        misses = gr.Dataframe(label="What each run got wrong", wrap=True, max_height=400)
        go.click(testset_view, [what, picked, version, custom, effort, pass_mark, per_day, view, session],
                 [head, table, misses])
    return picked


# ------------------------------------------------------------------ 🧠 Inside & caching (Lab 4)
def attention_view(text):
    from . import inside
    pieces, w, source = inside.attention_for(text or presets.ASHA)
    last = inside.top_links(pieces, w, -1, 5)
    links = ", ".join(f"**{p.strip()}** ({x:.2f})" for p, x in last)
    return inside.attention_html(pieces, w), f"Attention from {source}. The last token looks most at: {links}"


def kv_view(prompt_len, new_tokens, conversations):
    from . import inside
    p, n, c = int(prompt_len), int(new_tokens), int(conversations)
    without, with_ = inside.work_without_cache(p, n), inside.work_with_cache(p, n)
    mem = inside.kv_cache_bytes(**inside.QWEN_05B, tokens_=p + n) * c / 1e9
    return (f"**Work per layer:** {without:,} token computations re-reading everything, {with_:,} with the KV cache: "
            f"**{without / max(with_, 1):,.0f}× less**.\n\n"
            f"**Memory:** {c:,} conversation(s) of {p + n:,} tokens need **{mem:,.2f} GB** of KV cache on the small "
            f"open model (24 layers, 2 KV heads × 64 numbers, 16-bit). Bigger models need many times more.")


def cache_sim_view(model_key, n, gap):
    from . import inside
    rows = []
    for order in inside.ORDERS:
        s = inside.simulate(inside.scenario(order), int(n), float(gap), model_key)
        rows.append({"Order": order, "Cached start (tokens)": s["cacheable_tokens"], "Hit rate": f"{s['hit_rate']:.0%}",
                     "Cost": models.usd(s["cost"]), "Without caching": models.usd(s["no_cache_cost"]),
                     "Saving": f"{s['saving']:.0%}"})
    return pd.DataFrame(rows)


def cache_real_view(model_key, session=None):
    from . import providers
    articles = list(presets.ARTICLES.items())
    rows = []
    for i, q in enumerate(["When is my bill due?", "How much is the late fee?"]):
        r = providers.run(model_key, providers.Request(user=q, system=presets.POWERCO_SYSTEM, documents=articles,
                                                       cache=True), session)
        rows.append({"Request": i + 1, "Input tokens": r.input_tokens, "Read from cache": r.cached_tokens,
                     "Written to cache": r.cache_write_tokens, "Cost": models.usd(r.cost_usd),
                     "Seconds": round(r.latency_s, 2), "Answered by": r.provider})
    return pd.DataFrame(rows)


def build_inside_tab(gr, view, session):
    from . import inside
    with gr.Tab("🧠 Inside & caching (Lab 4)"):
        gr.HTML(concepts.banner(4, where="this tab"))
        gr.Markdown("### Self-attention (concepts 2, 3): which earlier words does each word look at?")
        att_text = gr.Textbox(presets.ASHA, lines=2, label="Text (load the open model in a notebook to see its real "
                                                           "attention; otherwise a toy learned from PowerCo's articles)")
        att_btn = gr.Button("Show attention")
        att_links = gr.Markdown()
        att_html = gr.HTML()
        att_btn.click(attention_view, att_text, [att_html, att_links])

        gr.Markdown("### KV cache (concept 17): work and memory while writing an answer")
        with gr.Row():
            kp = gr.Slider(10, 200_000, 2_000, step=10, label="Prompt tokens")
            kn = gr.Slider(1, 8_000, 200, step=1, label="Answer tokens")
            kc = gr.Slider(1, 500, 1, step=1, label="Conversations answered at once")
        kv_md = gr.Markdown()
        for c in (kp, kn, kc):
            c.change(kv_view, [kp, kn, kc], kv_md, show_progress="hidden")

        gr.Markdown("### Prompt caching (concepts 10, 11): same start, a tenth of the price, if the order is right")
        gr.Markdown(" → ".join(f"**{n}** ({c})" for n, _, c in inside.powerco_blocks()) +
                    "  ·  that's the first draft's order. The simulation compares it with the cache-friendly order and "
                    "with a 'personalised' system prompt.")
        with gr.Row():
            cm = gr.Dropdown([c for c in models.choices() if models.get(c[1]).provider_key], value="haiku", label="Model")
            cn = gr.Slider(10, 2000, 200, step=10, label="Requests")
            cg = gr.Slider(1, 900, 30, step=1, label="Seconds between requests (the cache lasts 5 minutes)")
        sim_btn = gr.Button("Simulate")
        sim_df = gr.Dataframe(wrap=True)
        sim_btn.click(cache_sim_view, [cm, cn, cg], sim_df)
        gr.Markdown("**For real:** send all 13 help articles twice with caching on. With a key you see the provider's "
                    "own cached-token count.")
        real_btn = gr.Button("Send twice to the model above")
        real_df = gr.Dataframe(wrap=True)
        real_btn.click(cache_real_view, [cm, session], real_df)
    return cm


# ------------------------------------------------------------------ 🎲 Next token & JSON (Lab 5)
def next_token_view(text, temperature, top_p):
    from . import sampling
    cands, logits, source = sampling.next_logits(text or "Your bill is", k=15)
    p = sampling.apply_temperature(logits, float(temperature))
    kept = sampling.top_p_filter(p, float(top_p))
    rows = "".join(
        f'<tr><td style="padding:2px 8px;font-family:monospace">{html.escape(repr(c))}</td>'
        f'<td style="width:320px"><div style="background:{"#d97706" if k > 0 else "#e5e7eb"};height:14px;'
        f'width:{max(1, int(300 * pp))}px"></div></td><td>{pp:.0%}</td>'
        f'<td style="color:#6b7280">{"can be picked" if k > 0 else "cut by top-p"}</td></tr>'
        for c, pp, k in zip(cands, p, kept))
    note = (f"Next-token probabilities from {source}, at temperature {temperature} and top-p {top_p}. "
            f"{int((kept > 0).sum())} of {len(p)} candidates can be picked; uncertainty "
            f"{sampling.entropy_bits(kept):.2f} bits.")
    return f'<div style="font:13px system-ui"><p>{note}</p><table>{rows}</table></div>'


def toy_write_view(prompt, temperature, top_p):
    from . import sampling
    runs = [sampling.generate(prompt or "A refund", 10, float(temperature), float(top_p), seed=s) for s in range(5)]
    return (f"**{sampling.distinct(runs):.0%} different** across 5 runs:\n\n" +
            "\n".join(f"{i + 1}. {r}" for i, r in enumerate(runs)))


def json_view(model_key, n, session=None):
    from . import sampling
    items = sampling.tickets()[: int(n)]
    words = sampling.extract(model_key, False, items, session)
    cleaned = sampling.extract(model_key, False, items, session, parse=sampling.parse_json_reply)
    schema = sampling.extract(model_key, True, items, session)
    table = pd.DataFrame([{"Way": w, "Usable (valid against the schema)": f"{r['valid']:.0%}",
                           "Intent right": f"{r['intent']:.0%}", "Urgency right": f"{r['urgency']:.0%}",
                           "Answered by": ", ".join(sorted({x['provider'] for x in r['rows']}))}
                          for w, r in [("Asked in words", words), ("Words + cleaning code", cleaned),
                                       ("Schema (structured outputs)", schema)]])
    bad = pd.DataFrame([{"Ticket": x["ticket"], "Reply": x["reply"][:160], "Problem": x["problems"]}
                        for x in words["rows"] if not x["valid"]])
    return table, bad


def build_next_tab(gr, view, session):
    from . import sampling
    with gr.Tab("🎲 Next token & JSON (Lab 5)"):
        gr.HTML(concepts.banner(5, where="this tab"))
        gr.Markdown("### Temperature and top-p (concept 5): how the next token is picked")
        nt_text = gr.Textbox("Your bill is", label="Text so far (the open model's real scores when it's loaded in a "
                                                   "notebook; otherwise a toy counted from PowerCo's articles)")
        with gr.Row():
            nt_t = gr.Slider(0, 2, 1.0, step=0.05, label="Temperature")
            nt_p = gr.Slider(0.05, 1, 1.0, step=0.05, label="Top-p")
        nt_html = gr.HTML()
        gr.Markdown("**Let the toy model write** with these settings (5 runs, different random seeds):")
        tw_prompt = gr.Textbox("A refund", label="Start")
        tw_md = gr.Markdown()
        for c in (nt_text, nt_t, nt_p):
            c.change(next_token_view, [nt_text, nt_t, nt_p], nt_html, show_progress="hidden")
        for c in (tw_prompt, nt_t, nt_p):
            c.change(toy_write_view, [tw_prompt, nt_t, nt_p], tw_md, show_progress="hidden")

        gr.Markdown("### Structured outputs (concept 9): JSON your code can read")
        gr.Markdown("Sort PowerCo's tickets into `intent`, `urgency`, `needs_human`, `account_id`: once asked in "
                    "words, once cleaned up by code, once with the schema sent to the model.")
        with gr.Accordion("The schema", open=False):
            gr.Code(json.dumps(sampling.TICKET_SCHEMA, indent=2), language="json")
        with gr.Row():
            jm = gr.Dropdown([c for c in models.choices() if c[1] != "offline"], value="haiku", label="Model")
            jn = gr.Slider(5, 30, 30, step=1, label="Tickets (3 calls each)")
        jgo = gr.Button("▶ Sort the tickets", variant="primary")
        jt = gr.Dataframe(wrap=True)
        jb = gr.Dataframe(label="Replies asked for in words that code couldn't use", wrap=True, max_height=320)
        jgo.click(json_view, [jm, jn, session], [jt, jb])
    return jm, [nt_text, nt_t, nt_p, tw_prompt], [nt_html, tw_md]
