"""Build the notebooks from their sources.

    python tools/build_notebooks.py

Writes notebooks/00_setup.ipynb and, for each lab in tools/nblabs/, a learner version with ✏️ TODOs
(notebooks/0N_*.ipynb) and a solved version (notebooks/solutions/0N_*_solution.ipynb).
A code cell given as code(solution, student) differs between the two.
"""
import importlib
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "nblabs"))
from nbcommon import SETUP, code, colab_badge, md  # noqa: E402
from llmlab import concepts  # noqa: E402

LABS = ["lab01", "lab02", "lab03", "lab04", "lab05", "lab06", "lab07", "lab08"]          # each module in tools/nblabs/ defines NAME and CELLS

SETUP_NB = [
    md(f"""
# Lab 0 · Setup: your LLM Concepts workspace

{colab_badge("00_setup")}

**Time:** about 15 minutes · **Runs in:** Google Colab (recommended) or Jupyter on your laptop

Seven labs, one for each step in the LLM Concepts decks. Each lab says at the top which of the 26 concepts it
covers, and every part is tagged with its concept number.

| Lab | Step | Concepts | Status |
|---|---|---|---|
""" + "\n".join(
        f"| {lab} | {t} | {', '.join(concepts.name(i) for i in ids)} | "
        f"{'ready' if lab in concepts.BUILT_LABS else 'coming'} |"
        for lab, (t, _, ids, _) in concepts.LABS.items()) + """

All labs share the **LLM Concepts Playground**, an app where you change one thing (model, prompt, text) and see
everything that depends on it. You can share it with colleagues who don't code.
"""),
    md("## 1. Get the code\n\nIn Colab this downloads the repo and installs its packages; on a laptop it finds the folder."),
    code(SETUP),
    md("""
## 2. Choose what answers

| Choice | Cost | What it's for | Set up |
|---|---|---|---|
| **Claude** (Haiku, Sonnet, Opus) | Paid per token; a lab costs cents | Real answers, real token counts and prices | Add a key (below) |
| **OpenAI, Gemini, Grok** | Paid per token | Compare companies on the same prompt | Add their keys the same way, or type them when asked |
| **Small open model** (Qwen2.5 0.5B) | Free; runs on Colab's GPU | Open vs closed; temperature; what's inside a model | Section 3 |
| **Offline demo** | Free | Lets every cell run anywhere | Nothing |

**Add a Claude API key in Colab:** create a key in the Claude Console (console.anthropic.com → API keys) and set a
monthly spend limit there. In Colab, open 🔑 **Secrets** in the left bar, add `ANTHROPIC_API_KEY`, switch on
*Notebook access*, then run the setup cell again. Never paste a key into a notebook cell.

Other companies use `OPENAI_API_KEY`, `GEMINI_API_KEY` and `XAI_API_KEY`. You don't have to add them now: when a
cell or the playground uses a model whose key is missing, it asks you (hidden input, kept only in memory).

The offline demo is **not a model**: fixed rules that react to your prompt so you can see the direction of an
effect. Never read its answers as evidence of quality.
"""),
    code('''from llmlab.providers import Request, run

req = Request(system="You are PowerCo's support assistant. Cite sources by ID.",
              user="I was charged twice for my bill on 2 Dec, two payments of ₹1,200. Can you refund the duplicate?",
              documents=[("duplicate-payments", "PowerCo reverses duplicate charges within 5 working days.")])
r = run("haiku", req)
print(r.text)
print(f"\\nAnswered by: {r.provider} · {r.input_tokens} tokens in, {r.output_tokens} out · ${r.cost_usd:.5f}")
print("Notes:", r.notes)'''),
    md("""
## 3. Optional: load the small open model

Labs 1, 4, 5 and 7 use a small open model you run yourself. It needs a GPU: in Colab, **Runtime → Change runtime
type → T4 GPU**, then run the setup cell and this one. The download is about 1 GB and takes a minute or two.
Without a GPU it is slow but works; with no network the offline demo stands in.
"""),
    code('''from llmlab import providers
LOAD_OPEN_MODEL = False          # set to True to download and load it
if LOAD_OPEN_MODEL:
    print(providers.load_open_model())
    print(run("open", req).text)
print("Answering now:", providers.mode())'''),
    md("""
## 4. Open the playground

In Colab the next cell prints a public link you can send to colleagues (it works while this notebook runs).
"""),
    code('''from llmlab.playground import launch
app = launch()
# app.close()   # stops it'''),
    md("You're set up. Start with **Lab 1 · Choose the model**: `notebooks/01_choose_the_model.ipynb`. The labs "
       "follow the decks' order, but each one also stands alone. Finish with the **Capstone** "
       "(`notebooks/08_capstone.ipynb`): the whole assistant, and a one-page summary for a manager."),
]


def build(cells, solution: bool):
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}}
    for n, c in enumerate(cells):
        if c[0] == "md":
            cell = nbf.v4.new_markdown_cell(c[1])
        else:
            cell = nbf.v4.new_code_cell(c[1] if (solution or c[2] is None) else c[2])
        cell.id = f"cell-{n:03d}"              # fixed IDs, so a rebuild is identical (CI checks this)
        nb.cells.append(cell)
    return nb


def main():
    nbdir = ROOT / "notebooks"
    (nbdir / "solutions").mkdir(parents=True, exist_ok=True)
    nbf.write(build(SETUP_NB, True), nbdir / "00_setup.ipynb")
    for name in LABS:
        lab = importlib.import_module(name)
        nbf.write(build(lab.CELLS, False), nbdir / f"{lab.NAME}.ipynb")
        nbf.write(build(lab.CELLS, True), nbdir / "solutions" / f"{lab.NAME}_solution.ipynb")
    from llmlab import quiz
    (ROOT / "docs" / "quizzes.md").write_text(quiz.markdown(False) + "\n", encoding="utf-8")
    (ROOT / "docs" / "quiz_answers.md").write_text(quiz.markdown(True) + "\n", encoding="utf-8")
    print("Built", 1 + 2 * len(LABS), "notebooks in", nbdir, "and docs/quizzes.md")


if __name__ == "__main__":
    main()
