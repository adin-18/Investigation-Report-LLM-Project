"""
Database setup. Creates the MySQL database named in .env (DB_NAME) if it
does not exist, then applies every .sql file in this folder in file-name
order. Connection settings are read from .env.

Usage:
    python migrations/run_migrations.py
"""

from dotenv import load_dotenv
load_dotenv()
import os
import sys
import glob
from sqlalchemy import create_engine, text


def get_engine(include_db: bool = True):
    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "3306")
    user = os.environ.get("DB_USER", "root")
    password = os.environ.get("DB_PASSWORD")
    db_name = os.environ.get("DB_NAME", "fraud_investigation")

    if not password:
        print("ERROR: set DB_PASSWORD environment variable before running.")
        sys.exit(1)

    if include_db:
        url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{db_name}"
    else:
        url = f"mysql+pymysql://{user}:{password}@{host}:{port}/"

    return create_engine(url)


def ensure_database_exists():
    db_name = os.environ.get("DB_NAME", "fraud_investigation")
    engine = get_engine(include_db=False)
    with engine.connect() as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS {db_name} DEFAULT CHARACTER SET utf8mb4"))
        conn.commit()
    print(f"Database '{db_name}' ready.")


def run_migrations():
    engine = get_engine(include_db=True)
    sql_files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "*.sql")))

    if not sql_files:
        print("No .sql files found in this folder.")
        return

    with engine.connect() as conn:
        for filepath in sql_files:
            filename = os.path.basename(filepath)
            print(f"Running {filename} ...")
            with open(filepath, "r") as f:
                sql_script = f.read()

            # Split on semicolons that terminate statements; simple and sufficient
            # for these migration files (no stored procedures with embedded ';').
            statements = [s.strip() for s in sql_script.split(";") if s.strip()]
            for statement in statements:
                conn.execute(text(statement))
            conn.commit()
            print(f"  -> {filename} applied successfully.")

    print("\nAll migrations applied.")


if __name__ == "__main__":
    ensure_database_exists()
    run_migrations()