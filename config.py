import logging
import os

from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
# Ключ от ProxyAPI (или другого OpenAI-совместимого прокси)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# Базовый URL прокси. По умолчанию — ProxyAPI
OPENAI_BASE_URL = os.getenv(
    "OPENAI_BASE_URL",
    "https://api.proxyapi.ru/openai/v1",
)

# Модель из задания курса
OPENAI_MODEL = "gpt-5-mini-2025-08-07"

# Сколько последних сообщений помнить на пользователя
MAX_CONTEXT_MESSAGES = 20

# Системный промпт — задаёт роль бота в диалоге
SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "Ты полезный ассистент в Telegram. Отвечай кратко и по делу на языке пользователя. "
        "Держи ответ обычно в пределах 1500–2500 символов: сначала план/суть, потом детали. "
        "Не пиши огромные простыни без структуры."
    ),
}


def validate_config() -> None:
    """Проверяет, что обязательные переменные окружения заданы."""
    missing = []
    if not BOT_TOKEN:
        missing.append("BOT_TOKEN")
    if not OPENAI_API_KEY:
        missing.append("OPENAI_API_KEY")

    if missing:
        raise ValueError(
            "Не заданы переменные в .env: " + ", ".join(missing)
        )


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
