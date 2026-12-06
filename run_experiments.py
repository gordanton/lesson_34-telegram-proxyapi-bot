"""Короткие прогоны для отчёта: temperature / max_tokens → эффект и usage."""

from __future__ import annotations

import json
from pathlib import Path

from openai import OpenAI

from config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL

PROMPT = (
    "Напиши короткий рекламный слоган для онлайн-школы вайбкодинга. "
    "Можно добавить одну метафору."
)

# У gpt-5-mini часть completion уходит в reasoning_tokens.
# Поэтому лимиты ставим с запасом, иначе ответ будет пустым.
RUNS = [
    {"n": 1, "temperature": 0.0, "max_tokens": 500},
    {"n": 2, "temperature": 0.3, "max_tokens": 700},
    {"n": 3, "temperature": 0.7, "max_tokens": 1000},
    {"n": 4, "temperature": 1.2, "max_tokens": 1200},
]

# Тариф ProxyAPI для GPT-5 mini (₽ за 1M токенов, с НДС)
PRICE_IN_PER_1M_RUB = 65.0
PRICE_OUT_PER_1M_RUB = 516.0


def estimate_cost_rub(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens / 1_000_000 * PRICE_IN_PER_1M_RUB
        + completion_tokens / 1_000_000 * PRICE_OUT_PER_1M_RUB
    )


def call_once(client: OpenAI, temperature: float, max_tokens: int) -> dict:
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        temperature=temperature,
        max_completion_tokens=max_tokens,
    )

    usage = response.usage
    text = (response.choices[0].message.content or "").strip()
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    total_tokens = getattr(usage, "total_tokens", 0) or (
        prompt_tokens + completion_tokens
    )

    details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = 0
    if details is not None:
        reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0

    # ProxyAPI иногда возвращает cost_rub прямо в usage
    api_cost = getattr(usage, "cost_rub", None)
    if api_cost is None:
        usage_dict = usage.model_dump() if hasattr(usage, "model_dump") else {}
        api_cost = usage_dict.get("cost_rub") or usage_dict.get("cost")

    estimated = estimate_cost_rub(prompt_tokens, completion_tokens)
    cost_rub = float(api_cost) if api_cost is not None else round(estimated, 6)

    return {
        "limit_param": "max_completion_tokens",
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "cost_rub": round(cost_rub, 6),
        "finish_reason": response.choices[0].finish_reason,
    }


def describe_effect(text: str, temperature: float, reasoning_tokens: int) -> str:
    words = len(text.split()) if text else 0
    if not text:
        return "пустой ответ (лимит съели reasoning-токены)"
    if temperature <= 0.2:
        style = "сжатый / более предсказуемый"
    elif temperature <= 0.5:
        style = "умеренная креативность"
    elif temperature <= 0.9:
        style = "заметная креативность"
    else:
        style = "высокая креативность / более свободный стиль"
    return f"{style}; ~{words} слов; reasoning={reasoning_tokens}"


def main() -> None:
    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    results = []

    for run in RUNS:
        print(
            f"\n=== Прогон #{run['n']} "
            f"t={run['temperature']} max={run['max_tokens']} ==="
        )
        try:
            data = call_once(client, run["temperature"], run["max_tokens"])
            effect = describe_effect(
                data["text"], run["temperature"], data["reasoning_tokens"]
            )
            row = {**run, **data, "effect": effect, "ok": True, "error": None}
            print(data["text"][:400] or "(пустой ответ)")
            print(
                f"tokens: prompt={data['prompt_tokens']} "
                f"completion={data['completion_tokens']} "
                f"(reasoning={data['reasoning_tokens']}) "
                f"total={data['total_tokens']} "
                f"cost≈{data['cost_rub']} ₽"
            )
            print(f"effect: {effect}")
        except Exception as exc:
            row = {
                **run,
                "ok": False,
                "error": str(exc),
                "text": "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "cost_rub": 0,
                "effect": f"ошибка: {exc}",
                "limit_param": "max_completion_tokens",
                "finish_reason": None,
            }
            print(f"ERROR: {exc}")

        results.append(row)

    out = Path("experiment_results.json")
    out.write_text(
        json.dumps(
            {
                "model": OPENAI_MODEL,
                "prompt": PROMPT,
                "price_in_per_1m_rub": PRICE_IN_PER_1M_RUB,
                "price_out_per_1m_rub": PRICE_OUT_PER_1M_RUB,
                "runs": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nСохранено: {out.resolve()}")


if __name__ == "__main__":
    main()
