from __future__ import annotations

import json
import re
from typing import Any

from app.config import OLLAMA_HOST, OLLAMA_MODEL

SYSTEM_PROMPT = """
Ты анализируешь телефонный разговор менеджера и клиента.
Верни ТОЛЬКО валидный JSON без Markdown:

{
  "summary": "",
  "call_type": "sales|technical|repeat|mixed|unknown",
  "participants": {"manager": "", "customer": ""},
  "customer_need": "",
  "agreements": [],
  "next_steps": [],
  "scores": {
    "greeting": "2|1|0|na",
    "needs": "2|1|0|na",
    "presentation": "2|1|0|na",
    "objections": "2|1|0|na",
    "closing": "2|1|0|na"
  },
  "notes": ""
}
""".strip()


def conversation_to_dialog(segments: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for seg in segments:
        role = seg.get("role") or seg.get("speaker") or "UNKNOWN"
        text = seg.get("text") or ""
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def analyze_with_ollama(
    segments: list[dict[str, Any]],
    *,
    model: str | None = None,
    host: str | None = None,
) -> dict[str, Any]:
    """Optional LLM post-processing via local Ollama."""
    try:
        import ollama
    except ImportError as exc:
        raise RuntimeError("Package ollama is not installed") from exc

    model = model or OLLAMA_MODEL
    host = host or OLLAMA_HOST
    client = ollama.Client(host=host)
    dialog = conversation_to_dialog(segments)

    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": dialog},
        ],
        options={"temperature": 0.1},
    )
    text = response["message"]["content"]

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {"raw_response": text, "parse_error": True}
