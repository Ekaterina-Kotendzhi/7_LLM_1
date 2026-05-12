# Публикация на GitHub

Эта папка подготовлена как чистая версия проекта для GitHub.

## Что включено

- `bot.py` — исходный код Telegram-бота.
- `requirements.txt` — зависимости Python.
- `README.md` — инструкция установки и описание функций.
- `.env.example` — безопасный пример переменных окружения без реальных токенов.
- `.gitignore` — исключает `.env`, виртуальное окружение, логи и SQLite-базы.
- `COMPARATIVE_ANALYSIS.md` — первоначальный сравнительный анализ режимов.
- `MEMORY_BEHAVIOR_REPORT.md` — отчёт по поведению памяти.
- `LICENSE` — MIT-лицензия.

## Что не включено

- `.env` с реальными токенами.
- `bot_memory.sqlite3` с локальной историей.
- `.venv/`.
- `logs/`.
- `__pycache__/`.

## Быстрая публикация

```bash
git init
git add .
git commit -m "Initial Telegram memory bot"
git branch -M main
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```

Перед публикацией проверьте, что в репозиторий не попал файл `.env`.
