"""
utils/logging_config.py

Shared logging setup used by every script in the project.

Writes to the console and to logs/pipeline.log, which rolls over to a new
file at midnight (TimedRotatingFileHandler) so it keeps working inside a
long-running process such as the web app. Rotated logs are deleted after
LOG_RETENTION_DAYS.

"""

import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_FILE = LOG_DIR / "pipeline.log"
LOG_RETENTION_DAYS = 30  # old daily logs beyond this are deleted automatically

_configured = False


def get_logger(name: str) -> logging.Logger:
    global _configured
    if not _configured:
        LOG_DIR.mkdir(exist_ok=True)

        file_handler = TimedRotatingFileHandler(
            filename=LOG_FILE,
            when="midnight",       # roll over to a new file at midnight
            interval=1,
            backupCount=LOG_RETENTION_DAYS,
            encoding="utf-8",
        )
        # Rolled-over files are named like pipeline.log.2026-07-29
        file_handler.suffix = "%Y-%m-%d"

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.StreamHandler(),  # console, unchanged
                file_handler,              # per-day rotating file
            ],
        )
        _configured = True
    return logging.getLogger(name)