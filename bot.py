"""Telegram-бот на aiogram с контекстом диалога и OpenAI."""

from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from config import BOT_TOKEN, validate_config
from context_manager import add_message, build_messages, clear_context
from openai_client import ask_openai
from welcome_loader import format_welcome_message

logger = logging.getLogger(__name__)

CLEAR_PHRASE = "очистить контекст"
# Лимит Telegram на одно текстовое сообщение — 4096 символов
TELEGRAM_MAX_LENGTH = 4000


def split_message(text: str, limit: int = TELEGRAM_MAX_LENGTH) -> list[str]:
    """Режет длинный ответ на куски, которые Telegram примет."""
    text = text or ""
    if len(text) <= limit:
        return [text] if text else ["(пустой ответ)"]

    chunks: list[str] = []
    rest = text
    while rest:
        if len(rest) <= limit:
            chunks.append(rest)
            break
        cut = rest.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    return chunks


async def reply_long(message: Message, text: str) -> None:
    for part in split_message(text):
        await message.answer(part)


async def cmd_start(message: Message) -> None:
    """Приветствие из homework/welcome_scenario.json (итог ДЗ)."""
    await reply_long(message, format_welcome_message())


async def cmd_clear(message: Message) -> None:
    """Очистка контекста по команде /clear."""
    clear_context(message.from_user.id)
    await message.answer("Контекст очищен. Начнём диалог заново.")


async def handle_clear_phrase(message: Message) -> None:
    """Очистка контекста по фразе из задания."""
    clear_context(message.from_user.id)
    await message.answer("Контекст очищен. Начнём диалог заново.")


async def handle_message(message: Message) -> None:
    """Основной обработчик: пользователь → OpenAI → ответ + обновление контекста."""
    user_id = message.from_user.id
    text = (message.text or "").strip()

    if not text:
        await message.answer("Пришли текстовое сообщение.")
        return

    logger.info("Сообщение от user_id=%s: %s", user_id, text[:200])

    # Показываем, что бот «думает»
    await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")

    messages = build_messages(user_id, text)
    answer = await ask_openai(messages)

    # Обновляем контекст только после успешного ответа бота
    add_message(user_id, "user", text)
    add_message(user_id, "assistant", answer)

    await reply_long(message, answer)


async def main() -> None:
    validate_config()

    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()

    dp.message.register(cmd_start, CommandStart())
    dp.message.register(cmd_clear, Command("clear"))
    # Точное совпадение фразы (без учёта регистра и лишних пробелов)
    dp.message.register(
        handle_clear_phrase,
        F.text.func(lambda t: bool(t) and t.strip().lower() == CLEAR_PHRASE),
    )
    dp.message.register(handle_message, F.text)

    logger.info("Бот запускается...")
    try:
        await dp.start_polling(bot)
    finally:
        await bot.session.close()
        logger.info("Бот остановлен")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Выход по сигналу пользователя")
