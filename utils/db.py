"""
utils/db.py

Single shared source for the MySQL connection, used by every script in the
project (loaders, agents, evaluation). Consolidates what was previously
copy-pasted identically into load_fraud_flags.py, load_historical_cases.py,
investigation_agent.py, and the smoke test scripts.

Usage, from any script:
    from utils.db import get_engine
    engine = get_engine()
"""

import os
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()


def get_engine():
    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "3306")
    user = os.environ.get("DB_USER", "root")
    password = os.environ.get("DB_PASSWORD")
    db_name = os.environ.get("DB_NAME", "fraud_investigation")

    if not password:
        raise RuntimeError("DB_PASSWORD not set check your .env file")

    url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{db_name}"
    return create_engine(url)