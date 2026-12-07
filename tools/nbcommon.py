"""Shared pieces for the notebook sources."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llmlab import concepts  # noqa: E402

OWNER_REPO = "aashaysocial27-maker/llm-concepts-labs"
REPO_URL = f"https://github.com/{OWNER_REPO}.git"

SETUP = f'''# Setup: run this cell first. It finds (or downloads) the course repo and your API key.
import os, sys, subprocess, pathlib

REPO_URL = "{REPO_URL}"
KIT_URL = ""          # aibuilderlabs.in fills this in when you download the notebook from the site

def _find_root():
    here = pathlib.Path.cwd()
    for p in [here, *here.parents]:
        if (p / "llmlab" / "__init__.py").exists():
            return p

ROOT = _find_root()
if ROOT is None:                                   # opened in Colab straight from GitHub
    ROOT = pathlib.Path("/content/llm-concepts-labs")
    if not ROOT.exists() and KIT_URL:              # the course code, from the link in this notebook
        import io, urllib.request, zipfile
        zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(KIT_URL).read())).extractall(ROOT)
    elif not ROOT.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(ROOT)], check=True)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)

from llmlab import keys
keys.load_all()            # Claude, OpenAI, Gemini, Grok keys from Colab Secrets; none is fine
from llmlab import providers
print("Answering now:", providers.mode())
print(f"Real API calls stop once this session spends ${{providers.budget():.2f}}; change it with providers.set_budget(5).")'''


def md(text):
    return ("md", text.strip("\n"))


def code(solution, student=None):
    return ("code", solution.strip("\n"), None if student is None else student.strip("\n"))


def colab_badge(nb_name: str) -> str:
    url = f"https://colab.research.google.com/github/{OWNER_REPO}/blob/main/notebooks/{nb_name}.ipynb"
    return f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


def concept_header(lab: int) -> tuple:
    """The 'concepts covered' box, as markdown so it shows before anything runs (GitHub, Colab, Jupyter)."""
    title, question, ids, nb = concepts.LABS[lab]
    rows = "\n".join(f"| **{i}** | **{concepts.CONCEPTS[i][0]}** | {concepts.CONCEPTS[i][2]} |" for i in ids)
    chains = ", ".join(c for c, m in concepts.CHAINS.items() if set(ids) & set(m))
    return md(f"""
> ### 🎯 Concepts covered in this lab
> Step {lab} of 7 · **{title}** · *{question}*
>
> | # | Concept | In one line |
> |---|---|---|
{chr(10).join("> " + r for r in rows.splitlines())}
>
> Part of the **{chains}** chain(s). Each part below is tagged with its concept number, as in the LLM Concepts decks.
""")


def concept_tag(*ids: int) -> str:
    """A short tag for a part's heading, e.g. '🏷️ Concept 1 · Tokenization'."""
    return "🏷️ " + " · ".join(f"Concept {i}: {concepts.CONCEPTS[i][0]}" for i in ids)
