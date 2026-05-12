from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from io import BytesIO
from logging.handlers import RotatingFileHandler
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv
import httpx
from openai import APIConnectionError, APIStatusError, AuthenticationError, AsyncOpenAI, RateLimitError
from telegram import BotCommand, ReplyKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters
from telegram.request import HTTPXRequest

MemoryMode = Literal["on", "off"]

MAX_HISTORY_MESSAGES = 20
DEFAULT_DB_PATH = "bot_memory.sqlite3"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_REQUEST_TIMEOUT = 60.0
DEFAULT_OPENAI_MAX_RETRIES = 2
ENV_PATH = Path(__file__).resolve().with_name(".env")

BASE_SYSTEM_PROMPT = (
    "Ты полезный Telegram-ассистент. Отвечай кратко и по делу, "
    "учитывай язык пользователя и не придумывай факты. "
    "Если пользователь присылает стихотворение, песню, цитату или другой узнаваемый текст, "
    "не считай его автором автоматически: сначала проверь, может ли это быть известное произведение."
)

BOT_DESCRIPTION = (
    "🤖 Я бот для сравнения поведения LLM в двух режимах:\n"
    "🧠 с долгосрочной памятью — учитываю историю диалога из SQLite;\n"
    "💨 без памяти — отвечаю только на текущее сообщение.\n\n"
    "Можно переключать режимы, очищать историю и смотреть сохранённый контекст."
)

COMMANDS_DESCRIPTION = (
    "📌 Команды:\n"
    "/memory_on — 🧠 включить долгосрочную память\n"
    "/memory_off — 💨 выключить память\n"
    "/clear — 🧹 очистить историю\n"
    "/remember факт — 💾 сохранить важный факт\n"
    "/forget id/all/текст — 🗑️ удалить факт\n"
    "/status — 📊 показать режим и размер истории\n"
    "/context — 🔎 вывести сохранённый контекст\n"
    "/about — ℹ️ описание бота"
)

MAIN_MENU_KEYBOARD = ReplyKeyboardMarkup(
    [
        ["/memory_on", "/memory_off"],
        ["/remember", "/forget"],
        ["/status", "/context"],
        ["/clear", "/about"],
    ],
    resize_keyboard=True,
    input_field_placeholder="Выберите команду или напишите сообщение",
)

BOT_COMMANDS = [
    BotCommand("start", "👋 приветствие и меню"),
    BotCommand("memory_on", "🧠 включить память"),
    BotCommand("memory_off", "💨 выключить память"),
    BotCommand("clear", "🧹 очистить историю"),
    BotCommand("remember", "💾 сохранить важный факт"),
    BotCommand("forget", "🗑️ удалить сохранённый факт"),
    BotCommand("status", "📊 режим и размер истории"),
    BotCommand("context", "🔎 сводка и JSON-файл контекста"),
    BotCommand("about", "ℹ️ описание бота"),
]

logger = logging.getLogger(__name__)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def redact_url(url: str | None) -> str | None:
    if not url:
        return None

    parsed = urlsplit(url)
    if not parsed.username and not parsed.password:
        return url

    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    return urlunsplit((parsed.scheme, f"***:***@{host}{port}", parsed.path, parsed.query, parsed.fragment))


def mask_secret(value: str, visible_prefix: int = 6, visible_suffix: int = 4) -> str:
    if len(value) <= visible_prefix + visible_suffix:
        return "***"
    return f"{value[:visible_prefix]}...{value[-visible_suffix:]}"


def configure_logging() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, level_name, logging.INFO)
    log_format = "%(asctime)s %(levelname)s %(name)s: %(message)s"

    handlers: list[logging.Handler] = [logging.StreamHandler()]

    log_file = os.getenv("LOG_FILE", "logs/bot.log").strip()
    if log_file:
        max_bytes = int(os.getenv("LOG_MAX_BYTES", "1048576"))
        backup_count = int(os.getenv("LOG_BACKUP_COUNT", "3"))
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                log_file,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
        )

    logging.basicConfig(level=log_level, format=log_format, handlers=handlers, force=True)
    logging.getLogger("httpx").setLevel(os.getenv("HTTPX_LOG_LEVEL", "WARNING").upper())
    logging.getLogger("telegram").setLevel(os.getenv("TELEGRAM_LOG_LEVEL", "INFO").upper())


def load_environment() -> bool:
    return load_dotenv(dotenv_path=ENV_PATH, override=True)


def env_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class BotConfig:
    telegram_token: str
    openai_api_key: str
    db_path: str
    model: str
    temperature: float
    request_timeout: float
    openai_max_retries: int
    openai_base_url: str | None
    openai_http_proxy: str | None
    telegram_proxy_url: str | None
    save_history_when_memory_off: bool

    @classmethod
    def from_env(cls) -> "BotConfig":
        telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not telegram_token:
            raise RuntimeError("Set TELEGRAM_BOT_TOKEN in environment or .env")
        if not openai_api_key:
            raise RuntimeError("Set OPENAI_API_KEY in environment or .env")

        return cls(
            telegram_token=telegram_token,
            openai_api_key=openai_api_key,
            db_path=os.getenv("MEMORY_DB_PATH", DEFAULT_DB_PATH),
            model=os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
            temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.3")),
            request_timeout=float(os.getenv("REQUEST_TIMEOUT", str(DEFAULT_REQUEST_TIMEOUT))),
            openai_max_retries=int(os.getenv("OPENAI_MAX_RETRIES", str(DEFAULT_OPENAI_MAX_RETRIES))),
            openai_base_url=os.getenv("OPENAI_BASE_URL") or os.getenv("PROXY_API_BASE_URL") or None,
            openai_http_proxy=os.getenv("OPENAI_HTTP_PROXY") or None,
            telegram_proxy_url=os.getenv("TELEGRAM_PROXY_URL") or None,
            save_history_when_memory_off=env_bool("MEMORY_OFF_SAVE_HISTORY", False),
        )


@dataclass(frozen=True)
class MemoryRecord:
    user_id: int
    chat_history: list[dict[str, str]]
    memory_mode: MemoryMode
    created_at: str
    updated_at: str

    @property
    def is_memory_enabled(self) -> bool:
        return self.memory_mode == "on"

    @property
    def mode_indicator(self) -> str:
        return "🧠" if self.is_memory_enabled else "💨"


@dataclass(frozen=True)
class UserFact:
    id: int
    user_id: int
    fact: str
    created_at: str


class SQLiteMemoryStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS user_memory (
                    user_id INTEGER PRIMARY KEY,
                    chat_history TEXT NOT NULL DEFAULT '[]',
                    memory_mode TEXT NOT NULL DEFAULT 'off'
                        CHECK(memory_mode IN ('on', 'off')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS user_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    fact TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_user_facts_user_id
                ON user_facts(user_id)
                """
            )
            connection.commit()

    def count_records(self) -> int:
        with self._lock, self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS total FROM user_memory").fetchone()
            return int(row["total"])

    def get_or_create(self, user_id: int) -> MemoryRecord:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT user_id, chat_history, memory_mode, created_at, updated_at
                FROM user_memory
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

            if row is None:
                now = utc_now()
                connection.execute(
                    """
                    INSERT INTO user_memory (
                        user_id, chat_history, memory_mode, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (user_id, "[]", "off", now, now),
                )
                connection.commit()
                logger.info("Created memory record for user_id=%s", user_id)
                return MemoryRecord(user_id, [], "off", now, now)

            return self._row_to_record(row)

    def set_mode(self, user_id: int, mode: MemoryMode) -> MemoryRecord:
        self.get_or_create(user_id)
        with self._lock, self._connect() as connection:
            now = utc_now()
            connection.execute(
                """
                UPDATE user_memory
                SET memory_mode = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (mode, now, user_id),
            )
            connection.commit()
        logger.info("Memory mode changed for user_id=%s mode=%s", user_id, mode)
        return self.get_or_create(user_id)

    def clear_history(self, user_id: int) -> MemoryRecord:
        self.get_or_create(user_id)
        with self._lock, self._connect() as connection:
            now = utc_now()
            connection.execute(
                """
                UPDATE user_memory
                SET chat_history = ?, updated_at = ?
                WHERE user_id = ?
                """,
                ("[]", now, user_id),
            )
            connection.commit()
        logger.info("Cleared chat history for user_id=%s", user_id)
        return self.get_or_create(user_id)

    def append_exchange(self, user_id: int, user_text: str, assistant_text: str) -> MemoryRecord:
        record = self.get_or_create(user_id)
        now = utc_now()
        updated_history = [
            *record.chat_history,
            {"role": "user", "content": user_text, "ts": now},
            {"role": "assistant", "content": assistant_text, "ts": now},
        ][-MAX_HISTORY_MESSAGES:]

        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE user_memory
                SET chat_history = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (json.dumps(updated_history, ensure_ascii=False), now, user_id),
            )
            connection.commit()
        logger.info(
            "Saved exchange for user_id=%s history_messages=%s",
            user_id,
            len(updated_history),
        )
        return self.get_or_create(user_id)

    def list_facts(self, user_id: int) -> list[UserFact]:
        self.get_or_create(user_id)
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, user_id, fact, created_at
                FROM user_facts
                WHERE user_id = ?
                ORDER BY id ASC
                """,
                (user_id,),
            ).fetchall()
        return [
            UserFact(
                id=int(row["id"]),
                user_id=int(row["user_id"]),
                fact=str(row["fact"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def add_fact(self, user_id: int, fact: str) -> UserFact:
        self.get_or_create(user_id)
        normalized_fact = " ".join(fact.split())
        now = utc_now()
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO user_facts (user_id, fact, created_at)
                VALUES (?, ?, ?)
                """,
                (user_id, normalized_fact, now),
            )
            connection.commit()
            fact_id = int(cursor.lastrowid)
        logger.info("Saved long-term fact for user_id=%s fact_id=%s", user_id, fact_id)
        return UserFact(fact_id, user_id, normalized_fact, now)

    def forget_all_facts(self, user_id: int) -> int:
        self.get_or_create(user_id)
        with self._lock, self._connect() as connection:
            cursor = connection.execute("DELETE FROM user_facts WHERE user_id = ?", (user_id,))
            connection.commit()
            deleted_count = cursor.rowcount
        logger.info("Deleted all long-term facts for user_id=%s count=%s", user_id, deleted_count)
        return deleted_count

    def forget_fact_by_id(self, user_id: int, fact_id: int) -> bool:
        self.get_or_create(user_id)
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM user_facts WHERE user_id = ? AND id = ?",
                (user_id, fact_id),
            )
            connection.commit()
            deleted = cursor.rowcount > 0
        logger.info("Deleted long-term fact by id user_id=%s fact_id=%s deleted=%s", user_id, fact_id, deleted)
        return deleted

    def forget_facts_by_text(self, user_id: int, text: str) -> int:
        self.get_or_create(user_id)
        query = f"%{text.strip()}%"
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM user_facts WHERE user_id = ? AND fact LIKE ?",
                (user_id, query),
            )
            connection.commit()
            deleted_count = cursor.rowcount
        logger.info("Deleted long-term facts by text user_id=%s count=%s", user_id, deleted_count)
        return deleted_count

    def _row_to_record(self, row: sqlite3.Row) -> MemoryRecord:
        try:
            history = json.loads(row["chat_history"])
        except json.JSONDecodeError:
            logger.warning("Invalid JSON history for user_id=%s; using empty history", row["user_id"])
            history = []

        if not isinstance(history, list):
            history = []

        normalized_history = [
            {
                "role": str(item.get("role", "")),
                "content": str(item.get("content", "")),
                "ts": str(item.get("ts", "")),
            }
            for item in history
            if isinstance(item, dict) and item.get("role") in {"user", "assistant"}
        ][-MAX_HISTORY_MESSAGES:]

        return MemoryRecord(
            user_id=int(row["user_id"]),
            chat_history=normalized_history,
            memory_mode="on" if row["memory_mode"] == "on" else "off",
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )


def store_from_context(context: ContextTypes.DEFAULT_TYPE) -> SQLiteMemoryStore:
    return context.application.bot_data["memory_store"]


def client_from_context(context: ContextTypes.DEFAULT_TYPE) -> AsyncOpenAI:
    return context.application.bot_data["openai_client"]


def model_from_context(context: ContextTypes.DEFAULT_TYPE) -> str:
    return context.application.bot_data["openai_model"]


def temperature_from_context(context: ContextTypes.DEFAULT_TYPE) -> float:
    return context.application.bot_data["openai_temperature"]


def save_history_when_memory_off_from_context(context: ContextTypes.DEFAULT_TYPE) -> bool:
    return context.application.bot_data["save_history_when_memory_off"]


def user_id_from_update(update: Update) -> int | None:
    if update.effective_user is None:
        return None
    return update.effective_user.id


def render_history_for_prompt(history: list[dict[str, str]]) -> str:
    if not history:
        return "Сохранённый контекст пуст."

    rendered_messages = []
    for message in history[-MAX_HISTORY_MESSAGES:]:
        speaker = "Пользователь" if message["role"] == "user" else "Ассистент"
        rendered_messages.append(f"{speaker}: {message['content']}")
    return "\n".join(rendered_messages)


def render_facts_for_prompt(facts: list[UserFact]) -> str:
    if not facts:
        return "Долгосрочные факты не сохранены."
    return "\n".join(f"- {fact.fact}" for fact in facts)


def compact_text(text: str, max_length: int = 120) -> str:
    compacted = " ".join(text.split())
    if len(compacted) <= max_length:
        return compacted
    return f"{compacted[: max_length - 1]}…"


def build_facts_summary(facts: list[UserFact], max_items: int = 5) -> str:
    if not facts:
        return "• долгосрочных фактов нет"
    rendered_facts = [f"• #{fact.id}: {compact_text(fact.fact)}" for fact in facts[-max_items:]]
    return "\n".join(rendered_facts)


def build_context_summary(record: MemoryRecord, facts: list[UserFact]) -> str:
    history = record.chat_history
    mode_title = "с памятью" if record.is_memory_enabled else "без памяти"
    if not history:
        return (
            f"{record.mode_indicator} Краткое содержание переписки\n\n"
            f"Режим: {mode_title}\n"
            "Сохранённых сообщений пока нет.\n"
            f"Долгосрочных фактов: {len(facts)}\n\n"
            f"Сохранённые факты:\n{build_facts_summary(facts)}\n\n"
            "Полный контекст отправлю отдельным JSON-файлом."
        )

    user_messages = [item for item in history if item["role"] == "user"]
    assistant_messages = [item for item in history if item["role"] == "assistant"]
    last_user_topics = [compact_text(item["content"]) for item in user_messages[-3:]]
    last_assistant_reply = compact_text(assistant_messages[-1]["content"]) if assistant_messages else "ответов пока нет"

    topics = "\n".join(f"• {topic}" for topic in last_user_topics) if last_user_topics else "• нет сообщений пользователя"
    return (
        f"{record.mode_indicator} Краткое содержание переписки\n\n"
        f"Режим: {mode_title}\n"
        f"Сохранено сообщений: {len(history)} из {MAX_HISTORY_MESSAGES}\n"
        f"Сообщений пользователя: {len(user_messages)}\n"
        f"Ответов бота: {len(assistant_messages)}\n"
        f"Долгосрочных фактов: {len(facts)}\n\n"
        f"Сохранённые факты:\n{build_facts_summary(facts)}\n\n"
        f"Последние темы пользователя:\n{topics}\n\n"
        f"Последний ответ бота:\n• {last_assistant_reply}\n\n"
        "Полный контекст отправляю отдельным JSON-файлом."
    )


def build_context_file(record: MemoryRecord, facts: list[UserFact]) -> BytesIO:
    payload = {
        "user_id": record.user_id,
        "memory_mode": record.memory_mode,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "messages_count": len(record.chat_history),
        "max_history_messages": MAX_HISTORY_MESSAGES,
        "long_term_facts": [
            {
                "id": fact.id,
                "fact": fact.fact,
                "created_at": fact.created_at,
            }
            for fact in facts
        ],
        "chat_history": record.chat_history,
    }
    document = BytesIO(json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))
    document.name = f"context_{record.user_id}.json"
    return document


def build_system_prompt(record: MemoryRecord, facts: list[UserFact]) -> str:
    if not record.is_memory_enabled:
        return (
            f"{BASE_SYSTEM_PROMPT}\n\n"
            "Режим памяти выключен: не используй прошлые сообщения, "
            "сохранённые факты и историю; обрабатывай текущий запрос как новый диалог."
        )

    return (
        f"{BASE_SYSTEM_PROMPT}\n\n"
        "Режим долгосрочной памяти включён. Ниже сохранённые факты и контекст из SQLite; "
        "учитывай его при ответе, если он релевантен.\n\n"
        "Долгосрочные факты о пользователе:\n"
        f"{render_facts_for_prompt(facts)}\n\n"
        "Последние сообщения диалога:\n"
        f"{render_history_for_prompt(record.chat_history)}"
    )


def build_api_messages(record: MemoryRecord, facts: list[UserFact], current_user_text: str) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": build_system_prompt(record, facts)}]

    if record.is_memory_enabled:
        messages.extend(
            {"role": item["role"], "content": item["content"]}
            for item in record.chat_history[-MAX_HISTORY_MESSAGES:]
        )

    messages.append({"role": "user", "content": current_user_text})
    return messages


def build_openai_client(config: BotConfig) -> AsyncOpenAI:
    http_client = None
    if config.openai_http_proxy:
        http_client = httpx.AsyncClient(
            proxy=config.openai_http_proxy,
            timeout=httpx.Timeout(config.request_timeout),
        )
        logger.info("OpenAI HTTP proxy enabled: %s", redact_url(config.openai_http_proxy))

    if config.openai_base_url:
        logger.info("OpenAI-compatible API endpoint enabled: %s", config.openai_base_url)

    return AsyncOpenAI(
        api_key=config.openai_api_key,
        base_url=config.openai_base_url,
        http_client=http_client,
        timeout=config.request_timeout,
        max_retries=config.openai_max_retries,
    )


def build_telegram_request(proxy_url: str | None) -> HTTPXRequest | None:
    if not proxy_url:
        return None

    logger.info("Telegram HTTP proxy enabled: %s", redact_url(proxy_url))
    try:
        return HTTPXRequest(proxy=proxy_url)
    except TypeError:
        return HTTPXRequest(proxy_url=proxy_url)


async def setup_bot_menu(application: Application) -> None:
    await application.bot.set_my_commands(BOT_COMMANDS)
    logger.info("Telegram command menu configured")


async def generate_answer(
    client: AsyncOpenAI,
    model: str,
    temperature: float,
    messages: list[dict[str, str]],
) -> str:
    completion = await client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
        temperature=temperature,
    )
    content = completion.choices[0].message.content
    return content.strip() if content else "Не получил текстовый ответ от модели."


def model_error_message(error: Exception, mode_indicator: str) -> str:
    if isinstance(error, AuthenticationError):
        return (
            f"{mode_indicator} API отклонил ключ авторизации (401). "
            "Проверьте `OPENAI_API_KEY` в `.env` и, если используете proxy API, "
            "`OPENAI_BASE_URL` и ключ именно от этого провайдера."
        )

    if isinstance(error, RateLimitError):
        return (
            f"{mode_indicator} API временно ограничил запросы. "
            "Попробуйте позже или проверьте лимиты аккаунта."
        )

    if isinstance(error, APIConnectionError):
        return (
            f"{mode_indicator} Не удалось подключиться к API. "
            "Проверьте интернет, `OPENAI_BASE_URL`, `OPENAI_HTTP_PROXY` и таймауты."
        )

    if isinstance(error, APIStatusError):
        return (
            f"{mode_indicator} API вернул ошибку {error.status_code}. "
            "Проверьте настройки модели, endpoint и ключ API."
        )

    return f"{mode_indicator} Не удалось получить ответ модели. Проверьте ключ API и настройки."


async def send_long_message(update: Update, text: str) -> None:
    if update.effective_message is None:
        return

    max_length = 3900
    for start in range(0, len(text), max_length):
        await update.effective_message.reply_text(text[start : start + max_length])


def build_welcome_message(record: MemoryRecord, first_name: str | None) -> str:
    greeting_name = f", {first_name}" if first_name else ""
    mode_title = "с памятью" if record.is_memory_enabled else "без памяти"
    return (
        f"👋 Привет{greeting_name}!\n\n"
        f"{BOT_DESCRIPTION}\n\n"
        f"{record.mode_indicator} Сейчас активен режим: {mode_title}.\n\n"
        f"{COMMANDS_DESCRIPTION}\n\n"
        "✍️ Просто напиши сообщение, и я отвечу в выбранном режиме."
    )


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = user_id_from_update(update)
    if user_id is None:
        return

    record = store_from_context(context).get_or_create(user_id)
    first_name = update.effective_user.first_name if update.effective_user else None
    await update.effective_message.reply_text(
        build_welcome_message(record, first_name),
        reply_markup=MAIN_MENU_KEYBOARD,
    )


async def about_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = user_id_from_update(update)
    if user_id is None:
        return

    record = store_from_context(context).get_or_create(user_id)
    await update.effective_message.reply_text(
        f"{record.mode_indicator} Описание бота\n\n{BOT_DESCRIPTION}\n\n{COMMANDS_DESCRIPTION}",
        reply_markup=MAIN_MENU_KEYBOARD,
    )


async def memory_on_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = user_id_from_update(update)
    if user_id is None:
        return

    record = store_from_context(context).set_mode(user_id, "on")
    await update.effective_message.reply_text(
        f"{record.mode_indicator} Режим памяти включён. Я буду учитывать сохранённую историю.",
        reply_markup=MAIN_MENU_KEYBOARD,
    )


async def memory_off_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = user_id_from_update(update)
    if user_id is None:
        return

    record = store_from_context(context).set_mode(user_id, "off")
    await update.effective_message.reply_text(
        f"{record.mode_indicator} Режим без памяти включён. Новые запросы будут обрабатываться без истории.",
        reply_markup=MAIN_MENU_KEYBOARD,
    )


async def remember_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = user_id_from_update(update)
    if user_id is None:
        return

    fact_text = " ".join(context.args).strip()
    if not fact_text:
        await update.effective_message.reply_text(
            "💾 Напишите факт после команды.\nНапример: `/remember я люблю пиццу`",
            reply_markup=MAIN_MENU_KEYBOARD,
        )
        return

    store = store_from_context(context)
    record = store.get_or_create(user_id)
    fact = store.add_fact(user_id, fact_text)
    await update.effective_message.reply_text(
        f"{record.mode_indicator} Сохранил долгосрочный факт #{fact.id}: {fact.fact}",
        reply_markup=MAIN_MENU_KEYBOARD,
    )


async def forget_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = user_id_from_update(update)
    if user_id is None:
        return

    store = store_from_context(context)
    record = store.get_or_create(user_id)
    selector = " ".join(context.args).strip()

    if not selector:
        facts = store.list_facts(user_id)
        await update.effective_message.reply_text(
            (
                f"{record.mode_indicator} Чтобы удалить факт, укажите его id, текст или `all`.\n"
                "Примеры:\n"
                "/forget 3\n"
                "/forget пиццу\n"
                "/forget all\n\n"
                f"Текущие факты:\n{build_facts_summary(facts, max_items=20)}"
            ),
            reply_markup=MAIN_MENU_KEYBOARD,
        )
        return

    if selector.lower() == "all":
        deleted_count = store.forget_all_facts(user_id)
        message = f"{record.mode_indicator} Удалено фактов: {deleted_count}."
    elif selector.isdigit():
        deleted = store.forget_fact_by_id(user_id, int(selector))
        message = (
            f"{record.mode_indicator} Факт #{selector} удалён."
            if deleted
            else f"{record.mode_indicator} Факт #{selector} не найден."
        )
    else:
        deleted_count = store.forget_facts_by_text(user_id, selector)
        message = f"{record.mode_indicator} Удалено фактов по тексту `{selector}`: {deleted_count}."

    await update.effective_message.reply_text(message, reply_markup=MAIN_MENU_KEYBOARD)


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = user_id_from_update(update)
    if user_id is None:
        return

    record = store_from_context(context).clear_history(user_id)
    await update.effective_message.reply_text(
        f"{record.mode_indicator} История диалога очищена.",
        reply_markup=MAIN_MENU_KEYBOARD,
    )


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = user_id_from_update(update)
    if user_id is None:
        return

    record = store_from_context(context).get_or_create(user_id)
    facts_count = len(store_from_context(context).list_facts(user_id))
    mode_title = "с памятью" if record.is_memory_enabled else "без памяти"
    await update.effective_message.reply_text(
        (
            f"{record.mode_indicator} Текущий режим: {mode_title}\n"
            f"Сохранено сообщений: {len(record.chat_history)} из {MAX_HISTORY_MESSAGES}\n"
            f"Долгосрочных фактов: {facts_count}\n"
            f"Обновлено: {record.updated_at}"
        ),
        reply_markup=MAIN_MENU_KEYBOARD,
    )


async def context_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = user_id_from_update(update)
    if user_id is None or update.effective_message is None:
        return

    record = store_from_context(context).get_or_create(user_id)
    facts = store_from_context(context).list_facts(user_id)
    await update.effective_message.reply_text(
        build_context_summary(record, facts),
        reply_markup=MAIN_MENU_KEYBOARD,
    )
    await update.effective_message.reply_document(
        document=build_context_file(record, facts),
        filename=f"context_{record.user_id}.json",
        caption="📎 Полный сохранённый контекст в JSON.",
    )


async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = user_id_from_update(update)
    if user_id is None or update.effective_message is None or update.effective_message.text is None:
        return

    user_text = update.effective_message.text.strip()
    if not user_text:
        return

    store = store_from_context(context)
    record = store.get_or_create(user_id)
    facts = store.list_facts(user_id)
    messages = build_api_messages(record, facts, user_text)
    logger.info(
        "Received user message user_id=%s mode=%s history_messages=%s facts=%s request_messages=%s text_length=%s",
        user_id,
        record.memory_mode,
        len(record.chat_history),
        len(facts),
        len(messages),
        len(user_text),
    )

    await update.effective_chat.send_action(ChatAction.TYPING)

    started_at = perf_counter()
    try:
        answer = await generate_answer(
            client=client_from_context(context),
            model=model_from_context(context),
            temperature=temperature_from_context(context),
            messages=messages,
        )
    except Exception as error:
        logger.exception("Model request failed user_id=%s mode=%s", user_id, record.memory_mode)
        await update.effective_message.reply_text(model_error_message(error, record.mode_indicator))
        return

    elapsed_ms = int((perf_counter() - started_at) * 1000)
    logger.info(
        "Model response received user_id=%s mode=%s elapsed_ms=%s answer_length=%s",
        user_id,
        record.memory_mode,
        elapsed_ms,
        len(answer),
    )
    save_history = record.is_memory_enabled or save_history_when_memory_off_from_context(context)
    if save_history:
        updated_record = store.append_exchange(user_id, user_text, answer)
    else:
        updated_record = record
        logger.info("Skipped history save for user_id=%s because memory mode is off", user_id)
    await send_long_message(update, f"{updated_record.mode_indicator} {answer}")


def build_application() -> Application:
    env_loaded = load_environment()

    config = BotConfig.from_env()
    openai_client = build_openai_client(config)
    memory_store = SQLiteMemoryStore(config.db_path)

    logger.info(
        "Application config loaded env_path=%s env_loaded=%s model=%s db_path=%s request_timeout=%s max_retries=%s save_history_when_memory_off=%s api_key=%s base_url=%s",
        ENV_PATH,
        env_loaded,
        config.model,
        config.db_path,
        config.request_timeout,
        config.openai_max_retries,
        config.save_history_when_memory_off,
        mask_secret(config.openai_api_key),
        config.openai_base_url or "default",
    )
    logger.info("SQLite memory initialized: %s saved user records", memory_store.count_records())

    builder = Application.builder().token(config.telegram_token).post_init(setup_bot_menu)
    telegram_request = build_telegram_request(config.telegram_proxy_url)
    if telegram_request:
        builder = builder.request(telegram_request).get_updates_request(
            build_telegram_request(config.telegram_proxy_url)
        )

    application = builder.build()
    application.bot_data["memory_store"] = memory_store
    application.bot_data["openai_client"] = openai_client
    application.bot_data["openai_model"] = config.model
    application.bot_data["openai_temperature"] = config.temperature
    application.bot_data["save_history_when_memory_off"] = config.save_history_when_memory_off

    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", start_command))
    application.add_handler(CommandHandler("about", about_command))
    application.add_handler(CommandHandler("memory_on", memory_on_command))
    application.add_handler(CommandHandler("memory_off", memory_off_command))
    application.add_handler(CommandHandler("remember", remember_command))
    application.add_handler(CommandHandler("forget", forget_command))
    application.add_handler(CommandHandler("clear", clear_command))
    application.add_handler(CommandHandler("status", status_command))
    application.add_handler(CommandHandler("context", context_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_message))
    return application


def main() -> None:
    env_loaded = load_environment()
    configure_logging()
    logger.info("Starting Telegram bot env_path=%s env_loaded=%s", ENV_PATH, env_loaded)
    build_application().run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
