"""Хранение контекста диалога в оперативной памяти (dict)."""

from __future__ import annotations

import logging
from typing import Any

from config import MAX_CONTEXT_MESSAGES, SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# user_id -> список сообщений в формате OpenAI Chat API
_contexts: dict[int, list[dict[str, Any]]] = {}


def get_context(user_id: int) -> list[dict[str, Any]]:
    """Возвращает копию контекста пользователя (без system — его добавляет openai_client)."""
    if user_id not in _contexts:
        _contexts[user_id] = []
        logger.info("Создан пустой контекст для user_id=%s", user_id)
    return list(_contexts[user_id])


def add_message(user_id: int, role: str, content: str) -> None:
    """Добавляет сообщение в контекст и обрезает до MAX_CONTEXT_MESSAGES."""
    if user_id not in _contexts:
        _contexts[user_id] = []

    _contexts[user_id].append({"role": role, "content": content})

    if len(_contexts[user_id]) > MAX_CONTEXT_MESSAGES:
        _contexts[user_id] = _contexts[user_id][-MAX_CONTEXT_MESSAGES:]
        logger.debug(
            "Контекст user_id=%s обрезан до %s сообщений",
            user_id,
            MAX_CONTEXT_MESSAGES,
        )


def clear_context(user_id: int) -> None:
    """Очищает контекст конкретного пользователя."""
    _contexts[user_id] = []
    logger.info("Контекст очищен для user_id=%s", user_id)


def build_messages(user_id: int, user_text: str) -> list[dict[str, Any]]:
    """
    Собирает полный список messages для OpenAI:
    system + история + новое сообщение пользователя.
    """
    history = get_context(user_id)
    return [SYSTEM_PROMPT] + history + [{"role": "user", "content": user_text}]
