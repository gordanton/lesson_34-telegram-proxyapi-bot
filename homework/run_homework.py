"""Два прогона промпта приветственного бота: v1 и улучшенный v2."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL  # noqa: E402
TEMPERATURE = 0.2
MAX_COMPLETION_TOKENS = 2500
SYSTEM = (
    "Ты строго следуешь формату ответа из задания пользователя. "
    "Возвращай только валидный JSON-объект."
)


def extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"JSON не найден в ответе: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def run_once(client: OpenAI, prompt_path: Path) -> dict:
    user_prompt = prompt_path.read_text(encoding="utf-8")
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = (response.choices[0].message.content or "").strip()
    usage = response.usage.model_dump() if response.usage else {}
    parsed = None
    parse_ok = False
    parse_error = None
    try:
        parsed = extract_json(raw)
        parse_ok = True
    except Exception as exc:
        parse_error = str(exc)

    return {
        "prompt_file": prompt_path.name,
        "model": OPENAI_MODEL,
        "temperature": TEMPERATURE,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "system": SYSTEM,
        "raw": raw,
        "parsed": parsed,
        "json_valid": parse_ok,
        "parse_error": parse_error,
        "usage": usage,
    }


def main() -> None:
    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    results = {
        "v1": run_once(client, HERE / "prompt_v1.txt"),
        "v2": run_once(client, HERE / "prompt_v2.txt"),
    }
    out = HERE / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранено: {out}")

    for key, row in results.items():
        print(f"\n=== {key} | json_valid={row['json_valid']} ===")
        print(row["raw"][:500] or "(пусто)")
        print("usage:", row["usage"])

    if results["v2"]["json_valid"]:
        scenario = results["v2"]["parsed"]
        scenario_path = HERE / "welcome_scenario.json"
        scenario_path.write_text(
            json.dumps(scenario, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nИтоговый сценарий: {scenario_path}")


if __name__ == "__main__":
    main()
