"""Shared pieces for the notebook sources."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llmlab import concepts  # noqa: E402

OWNER_REPO = "aashaysocial27-maker/llm-concepts-labs"
REPO_URL = f"https://github.com/{OWNER_REPO}.git"

SETUP = f'''# Setup: run this cell first. It finds (or downloads) the course code and your API keys.

import os, sys, subprocess, pathlib
# What: Load Python's standard tools for files, folders and running commands. Why: the same setup has to work in Colab and on a laptop.

REPO_URL = "{REPO_URL}"
# What: Where the course code lives on GitHub. Why: Colab starts empty each time, so it needs to know where to fetch the code from.
KIT_URL = ""          # aibuilderlabs.in fills this in when you download the notebook from the site
# What: A download link for the course kit. Why: learners who get the notebook from the site download the code from there, not from GitHub.

def _find_root():
    # What: A helper that looks for the course folder here, or in any folder above. Why: on a laptop you open the notebook inside the course folder, so nothing needs downloading.
    here = pathlib.Path.cwd()
    # What: Start from the folder the notebook is running in. Why: that's the most likely place for the course folder.
    for p in [here, *here.parents]:
        # What: Check this folder, then each folder above it. Why: the notebook may be one or two folders down inside the course folder.
        if (p / "llmlab" / "__init__.py").exists():
            # What: The course folder is the one that contains the llmlab code. Why: that's the one thing every copy of the course has.
            return p

ROOT = _find_root()
# What: Look for the course folder. Why: if it's already here, the download steps below are skipped.
if ROOT is None:                                   # opened in Colab straight from GitHub
    # What: Not found: we're in Colab, opened straight from GitHub or the site. Why: then the code has to be fetched before anything else can run.
    ROOT = pathlib.Path("/content/llm-concepts-labs")
    # What: Use a folder in Colab's workspace. Why: it's where Colab keeps files for this session.
    if not ROOT.exists() and KIT_URL:              # the course code, from the link in this notebook
        # What: If there's a kit link, download the kit from it. Why: the site's link always matches the notebook you downloaded.
        import io, urllib.request, zipfile
        # What: Load the tools to download and unzip a file. Why: the kit arrives as one zip file.
        zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(KIT_URL).read())).extractall(ROOT)
        # What: Download the kit and unzip it into the course folder. Why: one download brings all the code and data the labs need.
    elif not ROOT.exists():
        # What: Otherwise, with no kit link, copy the code from GitHub. Why: so the notebook also works when opened straight from GitHub.
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(ROOT)], check=True)
os.chdir(ROOT)
# What: Move into the course folder. Why: the labs find their files (the test set, the help articles) from there.
sys.path.insert(0, str(ROOT))
# What: Tell Python where the course code is. Why: so lines like "from llmlab import models" work.
if "google.colab" in sys.modules:
    # What: In Colab, install the packages the course needs. Why: Colab starts fresh each session; on a laptop you install them once yourself.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)

from llmlab import keys   # What: Load the key helper. Why: it reads keys safely, so they never appear in the notebook.
keys.load_all()            # Claude, OpenAI, Gemini, Grok keys from Colab Secrets; none is fine
# What: Read any API keys you saved in Colab Secrets. Why: keys stay in Secrets, so sharing this notebook never shares your key (or your bill).
from llmlab import providers
# What: Load the code that sends questions to the models. Why: every lab uses it to ask models and count tokens and cost.
print("Answering now:", providers.mode())
# What: Say what will answer: real models (if you have keys) or the free offline demo. Why: know from the start whether the numbers you see are real or a demonstration.
print(f"Real API calls stop once this session spends ${{providers.budget():.2f}}; change it with providers.set_budget(5).")
# What: Show the spending cap for this session. Why: a safety net, so a loop of experiments can't run up a surprise bill.'''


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
    """A short tag for a part's heading, e.g. '🏷️ Concept 10 · Tokenization'."""
    return "🏷️ " + " · ".join(f"Concept {i}: {concepts.CONCEPTS[i][0]}" for i in ids)
