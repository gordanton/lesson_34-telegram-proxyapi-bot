"""Общение с OpenAI API через официальную библиотеку openai."""

from __future__ import annotations

import logging
from typing import Any

from openai import APIError, AsyncOpenAI, OpenAIError, RateLimitError

from config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL

logger = logging.getLogger(__name__)

# Один клиент на весь процесс бота.
# base_url указывает на ProxyAPI (OpenAI-совместимый эндпоинт).
client = AsyncOpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
)


async def ask_openai(messages: list[dict[str, Any]]) -> str:
    """
    Отправляет историю сообщений в OpenAI и возвращает текст ответа.

    Использует современный API (chat.completions), а не устаревший
    openai.ChatCompletion.create из старых примеров.
    """
    try:
        logger.info(
            "Запрос к ProxyAPI/OpenAI: base_url=%s, model=%s, messages=%s",
            OPENAI_BASE_URL,
            OPENAI_MODEL,
            len(messages),
        )
        response = await client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            # запас под reasoning у gpt-5-mini + видимый ответ
            max_completion_tokens=2500,
        )
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            logger.warning("OpenAI вернул пустой ответ")
            return "Модель вернула пустой ответ. Попробуй ещё раз."
        return answer

    except RateLimitError:
        logger.exception("Превышен лимит запросов OpenAI")
        return "Сейчас слишком много запросов к OpenAI. Подожди немного и попробуй снова."

    except APIError as exc:
        logger.exception("Ошибка API OpenAI: %s", exc)
        return "Ошибка при обращении к OpenAI. Попробуй позже."

    except OpenAIError as exc:
        logger.exception("Ошибка клиента OpenAI: %s", exc)
        return "Не удалось получить ответ от OpenAI. Проверь ключ и настройки."

    except Exception:
        logger.exception("Неожиданная ошибка при запросе к OpenAI")
        return "Произошла непредвиденная ошибка. Попробуй ещё раз."
