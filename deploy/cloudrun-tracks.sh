#!/usr/bin/env bash
# Deploy the 7 track playgrounds (LLM, RAG, System Design, Agents, Evals, Security, Deployment) to Cloud Run,
# straight from their public GitHub repos. In Cloud Shell:
#   git clone https://github.com/aashaysocial27-maker/llm-concepts-labs && bash llm-concepts-labs/deploy/cloudrun-tracks.sh
# Only some:  ONLY="rag evals" bash ...     Another region:  REGION=... bash ...     Build folders only:  DRY=1 bash ...
set -euo pipefail
OWNER="https://github.com/aashaysocial27-maker"
REGION="${REGION:-asia-south1}"
SRC="$HOME/aibl-src"; BUILD="$HOME/aibl-tracks-build"
declare -A REPO=([llm]=llm-concepts-labs [rag]=rag-concepts-labs [system-design]=ai-system-design-labs
  [agents]=ai-agents-labs [evals]=Evals-labs [security]=ai-security-labs [deployment]=deployments-labs)
declare -A PKG=([llm]=llmlab [rag]=raglab [system-design]=sdlab [agents]=agentlab [evals]=evallab
  [security]=seclab [deployment]=deplab)
ALL="llm rag system-design agents evals security deployment"

if [ -z "${DRY:-}" ]; then
  PROJECT="$(gcloud config get-value project 2>/dev/null || true)"
  if [ -z "$PROJECT" ]; then
    PROJECT="$(gcloud projects list --format='value(projectId)' --limit=1)"
    gcloud config set project "$PROJECT"
  fi
  echo "Project $PROJECT, region $REGION"
  gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
fi

mkdir -p "$SRC"
for t in ${ONLY:-$ALL}; do
  echo; echo "== $t"
  r="$SRC/${REPO[$t]}"
  rm -rf "$r"; git clone -q --depth 1 "$OWNER/${REPO[$t]}" "$r"
  d="$BUILD/$t"; rm -rf "$d"; mkdir -p "$d"
  # The course code only: no notebooks, docs, tests, CI or tools.
  git -C "$r" ls-files | grep -Ev '^(notebooks/|docs/|tests/|\.github/|tools/|requirements-)|^README\.md$|^requirements\.txt$' |
    while read -r f; do [ -f "$r/$f" ] && mkdir -p "$d/$(dirname "$f")" && cp -p "$r/$f" "$d/$f"; done
  grep -Ev '^(#|gradio|$)' "$r/requirements.txt" > "$d/requirements.txt" || true
  cat > "$d/app.py" <<PY
import gradio as gr
from ${PKG[$t]}.playground import CSS, build_ui
try:
    from llmlab.guide import HEAD
except ImportError:
    HEAD = None
build_ui().launch(css=CSS, theme=gr.themes.Soft(), ssr_mode=False, head=HEAD)
PY
  cat > "$d/Dockerfile" <<'DOCKER'
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "gradio==6.33.0"
COPY . .
ENV GRADIO_SERVER_NAME=0.0.0.0 PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False
CMD ["sh", "-c", "GRADIO_SERVER_PORT=${PORT:-7860} exec python app.py"]
DOCKER
  printf '__pycache__/\n*.pyc\n.gradio/\n' > "$d/.dockerignore"
  [ -n "${DRY:-}" ] && { echo "built $d"; continue; }
  gcloud run deploy "aibl-$t" --source "$d" --region "$REGION" --allow-unauthenticated \
    --memory 512Mi --cpu 1 --min-instances 0 --max-instances 2 --session-affinity --timeout 3600 --quiet
done

[ -n "${DRY:-}" ] && exit 0
echo; echo "Playground URLs (send these to Claude):"
for t in ${ONLY:-$ALL}; do
  echo "$t $(gcloud run services describe "aibl-$t" --region "$REGION" --format 'value(status.url)')"
done
