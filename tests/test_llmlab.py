import json
import os

from pytest import approx

os.environ.setdefault("LLMLAB_OFFLINE", "1")
os.environ.pop("ANTHROPIC_API_KEY", None)

from llmlab import checks, concepts, models, presets, providers, tokens  # noqa: E402


def test_every_concept_in_exactly_one_lab():
    concepts.check()
    assert len(concepts.CONCEPTS) == 26


def test_banner_and_map_name_the_concepts():
    html = concepts.banner(3)
    for i in (10, 11, 12, 13):
        assert concepts.CONCEPTS[i][0] in html
    assert "notebook ready" in concepts.map_html(playground_labs={3}) and "coming" not in concepts.map_html()


def test_tokenizer_round_trips_text():
    tok = tokens.tiny_bpe()
    for text in tokens.SAMPLES.values():
        ps = tok.pieces(text)
        assert "".join(p.text for p in ps) == text      # pieces cover the text exactly once
        assert tok.count(text) == len(ps) > 0


def test_bigger_vocabulary_fewer_tokens():
    text = tokens.SAMPLES["A help article"]
    assert tokens.train_bpe(3000).count(text) < tokens.train_bpe(300).count(text)


def test_prices_and_long_prompt_tier():
    assert models.get("haiku").price(100_000, 0) == approx(0.01)            # at $0.10/M
    assert models.get("haiku").price(200_000, 0) == approx(0.10)         # 200K at the higher $0.50/M
    assert models.get("opus").price(0, 1_000_000) == approx(20.0)
    for m in models.MODELS:
        assert checks.ref_cost(m, 150_000, 1000) == models.get(m).price(150_000, 1000)


def test_reference_answers_pass_their_checks(capsys):
    tok = tokens.tiny_bpe()
    small, big = tokens.train_bpe(300), tokens.train_bpe(3000)
    assert checks.check_tokens_per_word(checks.ref_tokens_per_word, small, big, tokens.corpus()[:10]) \
        is checks.ref_tokens_per_word
    assert checks.check_estimate_error(checks.ref_estimate_error, tok) is checks.ref_estimate_error
    assert checks.check_better_estimate(checks.ref_better_estimate, tok, 3.6, 3.0) is checks.ref_better_estimate
    assert checks.check_fits(checks.ref_fits) is checks.ref_fits
    assert checks.check_trim_history(checks.ref_trim_history) is checks.ref_trim_history
    assert checks.check_cost(checks.ref_cost) is checks.ref_cost
    assert "❌" not in capsys.readouterr().out


def test_unfinished_exercise_falls_back(capsys):
    def todo(*a):
        raise NotImplementedError
    assert checks.check_cost(todo) is checks.ref_cost
    assert "❌" in capsys.readouterr().out


def test_offline_answers_react_to_the_prompt():
    doc = [("duplicate-payments", presets.ARTICLES["duplicate-payments"])]
    grounded = providers.run("haiku", providers.Request(user=presets.ASHA, system=presets.POWERCO_SYSTEM,
                                                         documents=doc))
    assert "5 working days" in grounded.text and "[duplicate-payments]" in grounded.text
    assert grounded.provider == "offline" and not grounded.tokens_exact
    ungrounded = providers.run("haiku", providers.Request(user=presets.ASHA))
    assert "5 working days" not in ungrounded.text                     # confident, and not the policy
    opus = providers.run("opus", providers.Request(user=presets.ASHA, system=presets.POWERCO_SYSTEM, documents=doc))
    assert opus.cost_usd > grounded.cost_usd and opus.output_tokens > grounded.output_tokens
    js = providers.run("haiku", providers.Request(user=presets.ASHA, schema=json.loads(presets.TRIAGE_SCHEMA)))
    assert js.data["intent"] == "billing" and js.data["amount"] == 1200
    shot = providers.run("haiku", providers.Request(user="my lights are off since 6am",
                                                     examples=presets.parse_examples(presets.EXAMPLES_CLASSIFY)))
    assert shot.text == "outage"


def test_temperature_ignored_on_claude_used_on_open_model():
    req = providers.Request(user=presets.ASHA, temperature=1.6, seed=1,
                            documents=presets.parse_docs(presets.docs_text("duplicate-payments")))
    assert any("temperature" in n for n in providers.run("haiku", req).notes)
    assert providers.run("open", req).text != providers.run("open", req.copy(temperature=0.0)).text


def test_parsers():
    docs = presets.parse_docs(presets.docs_text("refunds", "duplicate-payments"))
    assert [d for d, _ in docs] == ["refunds", "duplicate-payments"]
    assert len(presets.parse_examples(presets.EXAMPLES_STYLE)) == 2


def test_playground_builds_and_runs():
    from llmlab import playground
    playground.build_ui()
    vals = playground._preset_values("Model choice: Haiku vs Opus, same prompt", {})
    assert len(vals) == 19
    _, user, docs = vals[:3]
    a, b = vals[3:11], vals[11:19]
    side = lambda s: [s[1], s[2], s[3], s[4], s[5], s[6], s[7]]  # noqa: E731
    out = playground.compare(user, docs, 1000, "Engineer view", *side(a), *side(b), a[0], b[0])
    table = out[2]
    assert any(r.startswith("● This answer costs") for r in table.iloc[:, 0])
    pieces, counts, price, bars = playground.token_view(tokens.SAMPLES["A help article"], 3000,
                                                        "PowerCo tiny BPE", 500, 200, 1000,
                                                        ["haiku", "open"], "Engineer view")
    assert "NO: too long" in price["Fits?"].tolist()                 # the open model's 32K window
    assert "higher price" in " ".join(price["Note"].tolist())        # Haiku's over-100K price


def test_guide_bridge_is_safe():
    """The missions bridge answers only the site and localhost, and never reads password boxes (API keys)."""
    from llmlab import guide
    assert "aibuilderlabs\\.in" in guide.BRIDGE_JS and "localhost" in guide.BRIDGE_JS
    assert "OK.test(e.origin)" in guide.BRIDGE_JS
    assert "input:not([type=password])" in guide.BRIDGE_JS and "type === 'password'" in guide.BRIDGE_JS
    assert guide.HEAD.startswith("<style>") and "<script>" in guide.HEAD
