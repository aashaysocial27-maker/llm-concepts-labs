"""Find the Claude API key: Colab Secrets first, then the environment. No key is fine: the offline demo answers."""
from __future__ import annotations

import os
import sys


def load_key() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return True
    if "google.colab" in sys.modules:
        try:
            from google.colab import userdata
            key = userdata.get("ANTHROPIC_API_KEY")
            if key:
                os.environ["ANTHROPIC_API_KEY"] = key
                return True
        except Exception:   # secret missing or notebook access not granted
            pass
    print("No Claude API key: Claude choices use the free offline demo. "
          "To use Claude, add ANTHROPIC_API_KEY in Colab's 🔑 Secrets panel and run this cell again.")
    return False
