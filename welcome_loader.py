"""Загрузка сценария приветствия из homework/welcome_scenario.json."""

from __future__ import annotations

import json
from pathlib import Path

SCENARIO_PATH = Path(__file__).with_name("homework") / "welcome_scenario.json"

_FALLBACK = {
    "title": "Вайбкодер",
    "steps": [
        "Привет! Я бот с памятью диалога.",
        "Напиши задачу одним сообщением.",
        "Чтобы сбросить историю — «очистить контекст» или /clear.",
    ],
    "notes": [],
}


def load_welcome_scenario() -> dict:
    try:
        return json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(_FALLBACK)


def format_welcome_message(scenario: dict | None = None) -> str:
    data = scenario or load_welcome_scenario()
    title = data.get("title", "Приветствие")
    steps = data.get("steps") or []
    lines = [str(title), ""]
    for i, step in enumerate(steps, start=1):
        lines.append(f"{i}. {step}")
    return "\n".join(lines).strip()
