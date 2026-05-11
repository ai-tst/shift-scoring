"""Initialize the shift_scoring database schema.

Drops all known tables in dependency order (if they exist), then
applies the schema from schema.sql.
"""
import logging
import sys
from pathlib import Path

from sqlalchemy import create_engine, text

DB_URL = "postgresql://shift_user:shift123@localhost:5432/shift_scoring"

# Order matters: child tables first, then parents.
TABLES_IN_DROP_ORDER = [
    "request_logs",
    "worker_store_profession_features",
    "worker_profession_features",
    "worker_store_features",
    "worker_features",
    "shifts",
    "professions",
    "stores",
    "workers",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("init_db")


def main() -> None:
    schema_path = Path(__file__).resolve().parent / "schema.sql"
    log.info("Reading schema from %s", schema_path)
    schema_sql = schema_path.read_text(encoding="utf-8")

    log.info("Connecting to %s", DB_URL)
    engine = create_engine(DB_URL, future=True)

    with engine.begin() as conn:
        log.info("Dropping existing tables (if any)")
        for table in TABLES_IN_DROP_ORDER:
            log.info("  DROP TABLE IF EXISTS %s", table)
            conn.execute(text(f"DROP TABLE IF EXISTS {table} CASCADE"))

        log.info("Applying schema.sql")
        conn.execute(text(schema_sql))

    with engine.connect() as conn:
        result = conn.execute(
            text(
                "SELECT tablename FROM pg_tables "
                "WHERE schemaname = 'public' ORDER BY tablename"
            )
        )
        tables = [row[0] for row in result]
    log.info("Tables now in public schema: %s", tables)
    log.info("Done.")


if __name__ == "__main__":
    main()
