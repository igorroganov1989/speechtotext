from __future__ import annotations

import re
from typing import Any


MANAGER_MARKERS = (
    "меня зовут",
    "компания",
    "вальфекс",
    "valfex",
    "чем могу",
    "подскажите пожалуйста номер",
    "менеджер",
)

CUSTOMER_MARKERS = (
    "я вам звоню",
    "хотел уточнить",
    "у меня вопрос",
    "когда приедет",
    "когда доставка",
)


def _score_speaker(texts: list[str], markers: tuple[str, ...]) -> int:
    blob = " ".join(texts).lower()
    return sum(1 for m in markers if m in blob)


def assign_roles(
    conversation: dict[str, Any],
    *,
    direction: str | None = None,
) -> dict[str, Any]:
    """
    Heuristic role mapping SPEAKER_xx -> manager | customer.

    direction:
      - inbound  — often customer speaks first
      - outbound — often manager speaks first
      - None     — ignore order, use text markers only
    """
    segments = conversation.get("segments", [])
    by_speaker: dict[str, list[str]] = {}
    order: list[str] = []

    for seg in segments:
        speaker = seg.get("speaker") or "UNKNOWN"
        text = seg.get("text") or ""
        by_speaker.setdefault(speaker, []).append(text)
        if speaker not in order and speaker != "UNKNOWN":
            order.append(speaker)

    scores: dict[str, dict[str, int]] = {}
    for speaker, texts in by_speaker.items():
        scores[speaker] = {
            "manager": _score_speaker(texts, MANAGER_MARKERS),
            "customer": _score_speaker(texts, CUSTOMER_MARKERS),
        }

    mapping: dict[str, str] = {}

    # Prefer marker scores when clear
    for speaker, sc in scores.items():
        if sc["manager"] > sc["customer"]:
            mapping[speaker] = "manager"
        elif sc["customer"] > sc["manager"]:
            mapping[speaker] = "customer"

    # Fill remaining by call direction / first speaker
    remaining = [s for s in order if s not in mapping]
    if remaining:
        first = order[0] if order else None
        if direction == "inbound" and first and first not in mapping:
            mapping[first] = "customer"
            remaining = [s for s in remaining if s != first]
        elif direction == "outbound" and first and first not in mapping:
            mapping[first] = "manager"
            remaining = [s for s in remaining if s != first]

        roles_left = [r for r in ("manager", "customer") if r not in mapping.values()]
        for speaker, role in zip(remaining, roles_left):
            mapping[speaker] = role

    # Ensure unknowns
    for speaker in by_speaker:
        mapping.setdefault(speaker, "unknown")

    labeled = []
    for seg in segments:
        speaker = seg.get("speaker") or "UNKNOWN"
        labeled.append(
            {
                **seg,
                "role": mapping.get(speaker, "unknown"),
            }
        )

    return {
        "direction": direction,
        "mapping": mapping,
        "scores": scores,
        "segments": labeled,
    }


def detect_direction_from_filename(filename: str) -> str | None:
    name = filename.lower()
    if re.search(r"inbound", name):
        return "inbound"
    if re.search(r"outbound", name):
        return "outbound"
    return None
