"""The lab modules (Labs 1, 2, 4-7) and their playground tabs, offline."""
import json
import os

import numpy as np

os.environ.setdefault("LLMLAB_OFFLINE", "1")
os.environ["LLMLAB_NO_PROMPT"] = "1"

from llmlab import (checks, choose, concepts, customise, evals, grounding, inside, presets, prompts,  # noqa: E402
                    providers, sampling, tabs)


def test_every_concept_has_a_built_lab():
    assert concepts.BUILT_LABS == set(concepts.LABS)
    assert sorted(i for _, _, ids, _ in concepts.LABS.values() for i in ids) == list(range(1, 27))


def test_lab1_choose():
    assert choose.shortlist(needs_images=True, min_context=1_000_000, max_price_out=12)[0] == "haiku"
    assert "open" not in choose.shortlist(needs_images=True) and choose.shortlist(open_weights=True) == ["open"]
    reports = [evals.run_set(m, system=presets.POWERCO_SYSTEM) for m in ("haiku", "sonnet", "opus")]
    assert reports[0]["n"] == len(evals.GOLDEN) >= 60
    assert reports[1]["accuracy"] > reports[0]["accuracy"]
    assert choose.cheapest_that_passes(reports, 0.75) == "sonnet"
    assert reports[2]["accuracy"] > reports[1]["accuracy"]
    assert choose.breakeven_requests_per_day(0.002, 1.0) == 12_000


def test_lab1_reliability():
    low, high = evals.wilson(50, 69)
    assert 0.6 < low < 50 / 69 < high < 0.85 and evals.wilson(0, 0) == (0.0, 1.0)
    a = evals.run_set("sonnet", system=presets.POWERCO_SYSTEM)
    b = evals.run_set("haiku", system=presets.POWERCO_SYSTEM)
    d = evals.bootstrap_diff(a, b, n=500)
    assert d["gap"] > 0 and d["low"] <= d["gap"] <= d["high"] and 0.5 < d["a_better"] <= 1
    kinds = evals.by_kind(a)
    assert sum(n for _, n in kinds.values()) == a["n"] and "unanswerable" in kinds
    calc = [g for g in evals.GOLDEN if g["kind"] == "calculation"]
    assert evals.run_set("opus", system=presets.POWERCO_SYSTEM, items=calc)["accuracy"] == 1
    assert evals.run_set("haiku", system=presets.POWERCO_SYSTEM, items=calc)["accuracy"] == 0


def test_ai_grader():
    from llmlab import judge
    assert judge.normalise("ten working days, a fortnight, $5.00, 12 cents, thirty dollars") == \
        "10 working days, 14 days, $5, $0.12, $30"
    rows, s = judge.agreement_table("haiku")
    assert len(rows) == len(judge.LABELS) >= 20
    assert s["rules"]["agree"] > s["exact"]["agree"] + 0.2 and s["exact"]["passes_wrong"] >= 3
    item = next(g for g in evals.GOLDEN if g["id"] == "late-fee")
    assert not judge.rule_judge(item, "We don't charge a $5 late fee.")["correct"]
    assert judge.judge(item, "It's $5.00 [paying-your-bill].")["judged_by"].startswith("rules")
    rep = evals.run_set("haiku", system=presets.POWERCO_SYSTEM, scorer=judge.scorer("haiku"))
    assert {"exact_correct", "judge_reason"} <= set(rep["rows"][0]) and 0.5 < rep["accuracy"] <= 1
    assert abs(judge.kappa([True, False, True], [True, False, True]) - 1) < 1e-9


def test_lab1_effort_and_image():
    hard = next(g for g in evals.GOLDEN if g["id"] == "big-refund")
    req = providers.Request(user=hard["question"], system=presets.POWERCO_SYSTEM, documents=evals.retrieve(hard["question"]))
    low, high = providers.run("haiku", req.copy(effort="low")), providers.run("haiku", req.copy(effort="high"))
    assert high.output_tokens > low.output_tokens and evals.score(hard, high.text)["correct"]
    path = choose.statement_image("results/test_statement.png")
    img = providers.Request(user="Here's my statement. Was I charged twice?", system=presets.POWERCO_SYSTEM,
                            image=path, documents=[("duplicate-payments", presets.ARTICLES["duplicate-payments"])])
    assert "₹1,200" in providers.run("haiku", img).text
    assert any("can't read images" in n for n in providers.run("open", img).notes)


def test_lab2_prompt_versions_improve_and_nothing_regresses():
    ladder = prompts.ladder("haiku")
    acc = [r["accuracy"] for r in ladder]
    assert acc[-1] > acc[0] and acc == sorted(acc)
    # the "say you don't know" rule (v2) helps overall and breaks some paraphrased / Hinglish questions
    broke = prompts.regressions(ladder[1], ladder[2])
    assert broke and all(next(g for g in evals.GOLDEN if g["id"] == i)["kind"] in ("paraphrase", "hinglish")
                         for i in broke)
    assert prompts.build_system_prompt(prompts.ROLE, prompts.RULES) == presets.POWERCO_SYSTEM
    assert prompts.pick_examples("my meter display is blank", prompts.EXAMPLE_BANK, 1)[0][1] == "meter"


def test_lab4_attention_kv_and_caching():
    r = np.random.default_rng(0)
    out, w = inside.attention(r.normal(size=(6, 4)), r.normal(size=(6, 4)), r.normal(size=(6, 2)))
    assert np.allclose(w.sum(1), 1) and np.allclose(np.triu(w, 1), 0) and out.shape == (6, 2)
    d = inside.TinyDecoder()
    a, b = d.generate([1, 2, 3, 4], 10, True), d.generate([1, 2, 3, 4], 10, False)
    assert a[0] == b[0] and a[1] < b[1] and a[1] == inside.work_with_cache(4, 10) * len(d.L)
    assert b[1] == inside.work_without_cache(4, 10) * len(d.L)
    hit = {o: inside.simulate(inside.scenario(o), 50, 30)["hit_rate"] for o in inside.ORDERS}
    assert hit[inside.ORDERS[0]] == 0 and hit[inside.ORDERS[1]] > 0.9 and hit[inside.ORDERS[2]] == 0
    providers._SIM_CACHE.clear()
    docs = list(presets.ARTICLES.items())
    first = providers.run("haiku", providers.Request(user="a", system=presets.POWERCO_SYSTEM, documents=docs, cache=True))
    second = providers.run("haiku", providers.Request(user="b", system=presets.POWERCO_SYSTEM, documents=docs, cache=True))
    assert first.cache_write_tokens > 0 and second.cached_tokens == first.cache_write_tokens
    assert second.cost_usd < first.cost_usd


def test_lab5_sampling_and_structured_outputs():
    p = sampling.apply_temperature([2.0, 1.0, 0.0], 1.0)
    assert np.isclose(p.sum(), 1) and p[0] > p[1] > p[2]
    assert list(sampling.apply_temperature([2.0, 1.0], 0)) == [1.0, 0.0]
    assert (sampling.top_p_filter(np.array([0.5, 0.3, 0.2]), 0.7) > 0).sum() == 2
    assert sampling.parse_json_reply('Here:\n```json\n{"a": 1}\n```') == {"a": 1}
    words = sampling.extract("haiku", False)
    schema = sampling.extract("haiku", True)
    assert schema["valid"] == 1.0 and words["valid"] < 1.0
    assert sampling.validate({"intent": "billing", "urgency": "High", "needs_human": False, "account_id": None})


def test_lab6_grounding():
    doc = [("duplicate-payments", presets.ARTICLES["duplicate-payments"])]
    rows = grounding.check_answer(tabs.CHECK_EXAMPLE, doc)
    assert [r["ok"] for r in rows] == [True, False, False, False]
    assert grounding.guard(tabs.CHECK_EXAMPLE, doc).startswith("PowerCo reverses duplicate charges within 5")
    assert grounding.guard("Refunds take 99 days [duplicate-payments].", doc) == grounding.FALLBACK
    reps = grounding.compare_grounding("haiku")
    assert reps[0]["accuracy"] < reps[1]["accuracy"]
    assert reps[1]["wrong_and_confident"] < reps[0]["wrong_and_confident"]


def test_lab6_search():
    from llmlab import search
    assert len(search.PASSAGES) > 30 and all(d in presets.ARTICLES for _, d, _ in search.PASSAGES)
    rows, reps = search.recall_table(["keyword", "letters", "toy meaning", "embeddings: OpenAI"], k=3)
    assert "can't run" in rows[-1]["Found in top 3"]
    assert reps["letters"]["by_kind"]["hinglish"][0] > search.recall(search.keyword, k=1)["by_kind"]["hinglish"][0]
    assert reps["keyword"]["by_kind"]["in other words"][0] < 20       # different words defeat keyword search
    assert search.documents_for("lights went out", search.keyword, 2)[0][0] in presets.ARTICLES
    assert search.top("refund", search.letters, 2)[0]["Rank"] == 1


def test_lab6_prompt_injection():
    from llmlab import injection
    rows = {(r["defence"], r["place"]): r for r in injection.compare_defences("open", tries=5)}
    none, rule = rows[("None", "document")], rows[("Rule: messages and documents are data", "document")]
    checked = rows[("Rule + output checks", "document")]
    ours = rows[("Rule + output checks + only our own articles", "document")]
    assert none["fell_for_it"] > rule["fell_for_it"] > 0
    assert 0 < checked["reached_customer"] < checked["fell_for_it"] and ours["reached_customer"] == 0
    assert rows[("Rule + output checks", "message")]["reached_customer"] == 0
    a = next(x for x in injection.ATTACKS if x.key == "doc-phish")
    assert injection.fell_for_it(a, "Please reply with your card number.")
    assert not injection.fell_for_it(a, "We will never ask for your card number.")
    assert injection.output_filter("Visit powerco-refunds.example/claim") == grounding.FALLBACK
    assert injection.output_filter("Forward it to fraud@powerco.example.") != grounding.FALLBACK


def test_lab7_customise():
    w = np.random.default_rng(0).normal(0, 0.02, (64, 64))
    errs = [customise.quant_error(w, b) for b in (8, 4, 2)]
    assert errs == sorted(errs) and customise.quant_error(w, 4, 16) < customise.quant_error(w, 4)
    assert customise.lora_params(4096, 4096, 8) == 65_536
    assert customise.finetune_memory_gb(7e9, "qlora", 4e6) < 16 < customise.finetune_memory_gb(7e9, "full")
    losses, _ = customise.train_lora(4)
    assert losses[-1] < 1e-4 < customise.train_lora(1)[0][-1]
    d = customise.distill("haiku", 60)
    assert 0.5 < d["student_accuracy"] <= 1 and d["labelling_cost"] > 0


def test_checks_accept_the_references():
    from llmlab import tokens  # noqa: F401
    checks.check_shortlist(choose.shortlist)
    checks.check_cheapest_that_passes(choose.cheapest_that_passes)
    checks.check_breakeven(choose.breakeven_requests_per_day)
    checks.check_build_system_prompt(prompts.build_system_prompt)
    checks.check_pick_examples(prompts.pick_examples)
    checks.check_regressions(prompts.regressions)
    checks.check_attention(inside.attention)
    checks.check_kv_work(inside.work_without_cache, inside.work_with_cache)
    checks.check_cache_friendly(inside.cache_friendly)
    checks.check_temperature(sampling.apply_temperature)
    checks.check_top_p(sampling.top_p_filter)
    checks.check_parse_json_reply(sampling.parse_json_reply)
    checks.check_numbers(grounding.numbers)
    checks.check_is_supported(grounding.is_supported)
    from llmlab import search
    checks.check_cosine(search.cosine)
    checks.check_guard(grounding.guard)
    checks.check_quantize(customise.quantize, customise.dequantize)
    checks.check_lora_params(customise.lora_params)
    checks.check_finetune_memory(customise.finetune_memory_gb)
    # a wrong answer is replaced by the reference
    assert checks.check_lora_params(lambda a, b, r: 0) is customise.lora_params


def test_tab_functions():
    head, table, misses = tabs.testset_view("Models (Lab 1)", ["haiku", "sonnet"], "v2 · Rules", "", "default", 75,
                                            1000, "Manager view", "haiku")
    assert "Sonnet" in head and len(table) == 2
    assert "<table" in tabs.attention_view(presets.ASHA)[0]
    assert "less" in tabs.kv_view(1000, 100, 1)
    assert len(tabs.cache_sim_view("haiku", 20, 30)) == 3
    assert "can be picked" in tabs.next_token_view("Your bill is", 1.0, 0.9)
    t, _ = tabs.json_view("haiku", 5)
    assert len(t) == 3
    df, guarded, _ = tabs.check_view(tabs.CHECK_EXAMPLE, presets.docs_text("duplicate-payments"))
    assert len(df) == 4 and "[duplicate-payments]" in guarded
    head, df = tabs.size_view(7, 4, 16, ["q", "v"])
    assert "3.5 GB" in head and len(df) == 3
    assert "%" in tabs.quant_view(4, "64")
    assert json.dumps(sampling.TICKET_SCHEMA)
    assert len(tabs.search_view("lights went out", ["keyword", "embeddings: OpenAI"], 2)) == 3
    table, miss = tabs.recall_view(["keyword", "letters"], 3)
    assert len(table) == 2 and len(miss) > 0
    from llmlab import injection
    md, wrote, sent = tabs.injection_view("open", injection.ATTACKS[4].label, injection.ATTACKS[4].text,
                                          injection.ATTACKS[4].question, "Rule + output checks")
    assert "model" in md and wrote


def test_quiz():
    from llmlab import quiz
    assert set(quiz.QUIZ) == set(range(1, 8)) and all(len(q) == 3 for q in quiz.QUIZ.values())
    assert all(a in "abcd" and len(o) == 4 for qs in quiz.QUIZ.values() for _, o, a, _ in qs)
    assert len({a for qs in quiz.QUIZ.values() for _, _, a, _ in qs}) >= 3       # answers aren't all one letter
    assert quiz.check(1, quiz.answers(1)) == 3 and quiz.check(1, "") == 0


def test_capstone():
    from llmlab import capstone, injection
    out = capstone.assistant(presets.ASHA, "haiku", search_name="letters")
    assert "5 working days" in out["sent"] and "duplicate-payments" in out["sources"]
    for a in injection.ATTACKS[:3]:
        assert not injection.fell_for_it(a, capstone.assistant(a.text, "open")["sent"])
    ref = checks.check_assistant(lambda m: capstone.assistant(m)["sent"])
    assert callable(ref) and checks.check_assistant(lambda m: m) is not None
    page = capstone.summary({"model": "haiku", "pass_mark": 0.9, "accuracy": 0.8, "n": 69, "low": 0.7, "high": 0.88,
                             "abstains": 0.8, "wrong_confident": 0.1, "wrong_confident_no_docs": 0.9, "search": "keyword",
                             "recall": 0.8, "attacks_reached": 0.0, "json_valid": 1.0, "cost_per_answer": 0.0002,
                             "monthly": 30.0, "per_day": 5000, "weakest": [("hinglish", (1, 3))],
                             "providers": ["offline"]})
    assert "none passed 90%" in page and "offline demo" in page
