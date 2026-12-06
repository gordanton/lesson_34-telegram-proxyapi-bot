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

logger = logging.getLogger(__name__)

CLEAR_PHRASE = "очистить контекст"


async def cmd_start(message: Message) -> None:
    """Приветствие и краткая инструкция."""
    await message.answer(
        "Привет! Я бот с памятью диалога на OpenAI.\n\n"
        "Просто напиши сообщение — я отвечу с учётом предыдущих реплик.\n"
        f"Чтобы сбросить историю, напиши: «{CLEAR_PHRASE}»\n"
        "или отправь команду /clear"
    )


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

    await message.answer(answer)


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
