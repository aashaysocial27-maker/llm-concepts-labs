# Do the lessons hold on real models?

**Not run yet.** The labs' numbers without a key come from the offline demo, which is built to show the
*direction* of each effect. This report checks each lesson on real models.

Run it once with your keys (about $1 to $5, capped at $10 by default):

```bash
export ANTHROPIC_API_KEY=...        # and/or OPENAI_API_KEY, GEMINI_API_KEY, XAI_API_KEY
python tools/validate_lessons.py --quick     # 20 questions; drop --quick for all 69
```

It replaces this file with a table of every lesson (✅ holds, ❌ doesn't: update the lab's text, ⏭️ couldn't be
checked with your keys) and saves every answer under `llmlab/data/recordings/`. Commit both: learners without a
key then see those real answers, labelled *recorded*, wherever they repeat the same experiment.
