"""Диалог с заготовленными системными промптами и сохранением контекста."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from openai import OpenAI

from config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, validate_config

PROMPTS_FILE = Path(__file__).with_name("prompts.json")
MAX_HISTORY_MESSAGES = 20  # user+assistant реплики (без system)


def load_prompts() -> list[dict]:
    data = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    return data["prompts"]


def build_system_message(selected: list[dict]) -> str:
    """Собирает один system из одного или нескольких шаблонов."""
    blocks: list[str] = []
    for prompt in selected:
        blocks.append(
            f"### {prompt['name']}\n"
            f"Роль: {prompt['role']}\n"
            f"Контекст: {prompt['context']}\n"
            f"Задача: {prompt['question']}\n"
            f"Формат ответа: {prompt['format']}"
        )
    return (
        "Ты работаешь в режиме выбранных системных промптов ниже. "
        "Учитывай все блоки. Отвечай на языке пользователя.\n\n"
        + "\n\n".join(blocks)
    )


def ask_model(client: OpenAI, messages: list[dict]) -> tuple[str, dict]:
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        max_completion_tokens=2000,
    )
    text = (response.choices[0].message.content or "").strip()
    usage = response.usage.model_dump() if response.usage else {}
    return text, usage


def print_menu(prompts: list[dict]) -> None:
    print("=" * 60)
    print("OpenAI API — диалог с заготовленными промптами")
    print("=" * 60)
    print("\nДоступные системные промпты:\n")
    for p in prompts:
        print(f"{p['id']}. {p['name']}")
    print("\nМожно выбрать несколько через запятую, например: 1,3,5")
    print("0 — выход")


def parse_selection(raw: str, prompts: list[dict]) -> list[dict] | None:
    """Парсит '1,3' или '1 3'. None — выход. [] — ошибка ввода."""
    raw = raw.strip()
    if raw == "0":
        return None

    parts = [p.strip() for p in raw.replace(";", ",").replace(" ", ",").split(",") if p.strip()]
    if not parts:
        return []

    by_id = {str(p["id"]): p for p in prompts}
    selected: list[dict] = []
    seen: set[str] = set()
    for part in parts:
        if part not in by_id:
            print(f"Неизвестный номер: {part}")
            return []
        if part not in seen:
            selected.append(by_id[part])
            seen.add(part)
    return selected


def print_usage(usage: dict) -> None:
    print(
        f"[usage] prompt={usage.get('prompt_tokens')} "
        f"completion={usage.get('completion_tokens')} "
        f"total={usage.get('total_tokens')} "
        f"cost_rub={usage.get('cost_rub', usage.get('cost'))}"
    )


def dialog_loop(client: OpenAI, selected: list[dict]) -> str:
    """
    Последовательность запросов с контекстом.
    Возвращает: 'menu' | 'exit'
    """
    names = ", ".join(p["name"] for p in selected)
    system = build_system_message(selected)
    history: list[dict] = []  # только user/assistant

    print("\n" + "-" * 60)
    print(f"Активные промпты: {names}")
    print("Команды: /clear — очистить контекст, /menu — сменить промпты, /exit — выход")
    print("-" * 60)

    while True:
        question = input("\nВаш вопрос: ").strip()
        if not question:
            continue
        if question.lower() in {"/exit", "exit", "выход"}:
            return "exit"
        if question.lower() in {"/menu", "menu", "меню"}:
            return "menu"
        if question.lower() in {"/clear", "clear", "очистить"}:
            history.clear()
            print("Контекст очищен.")
            continue

        messages = [{"role": "system", "content": system}] + history + [
            {"role": "user", "content": question}
        ]

        print("Отправляю запрос...")
        try:
            answer, usage = ask_model(client, messages)
        except Exception as exc:
            print(f"Ошибка запроса: {exc}")
            continue

        print("\n=== Ответ ===\n")
        print(answer or "(пустой ответ)")
        print()
        print_usage(usage)

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
        if len(history) > MAX_HISTORY_MESSAGES:
            history = history[-MAX_HISTORY_MESSAGES:]


def run_single_shot(client: OpenAI, prompt: dict) -> None:
    """Старый режим одного запроса: python openai_direct.py 1"""
    system = build_system_message([prompt])
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt["test_input"]},
    ]
    print(f"Одиночный прогон: {prompt['name']}")
    answer, usage = ask_model(client, messages)
    print("\n=== Ответ ===\n")
    print(answer or "(пустой ответ)")
    print()
    print_usage(usage)


def main() -> None:
    validate_config()
    prompts = load_prompts()
    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

    if len(sys.argv) > 1:
        choice = sys.argv[1].strip()
        if choice == "0":
            return
        selected = next((p for p in prompts if str(p["id"]) == choice), None)
        if not selected:
            print(f"Промпт с id={choice} не найден")
            sys.exit(1)
        run_single_shot(client, selected)
        return

    while True:
        print_menu(prompts)
        raw = input("\nВыберите системные промпты: ").strip()
        selected = parse_selection(raw, prompts)
        if selected is None:
            print("Выход.")
            break
        if not selected:
            print("Выберите хотя бы один номер.\n")
            continue

        result = dialog_loop(client, selected)
        if result == "exit":
            print("Выход.")
            break
        # иначе снова меню выбора промптов


if __name__ == "__main__":
    main()
