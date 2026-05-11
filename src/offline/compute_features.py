"""Offline PySpark pipeline: load parquet -> PostgreSQL, compute features.

Lab 2.2 architecture: local parquet files in ~/shift-scoring/data/ are loaded
into PostgreSQL operational tables, then PySpark SQL aggregations produce the
feature store tables.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import psycopg2
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
JDBC_JAR = "/tmp/postgresql-42.7.3.jar"

PG_HOST = "localhost"
PG_PORT = 5432
PG_DB = "shift_scoring"
PG_USER = "shift_user"
PG_PASSWORD = "shift123"

JDBC_URL = f"jdbc:postgresql://{PG_HOST}:{PG_PORT}/{PG_DB}"
JDBC_PROPS = {
    "user": PG_USER,
    "password": PG_PASSWORD,
    "driver": "org.postgresql.Driver",
}


def log(msg: str) -> None:
    print(f"[compute_features] {msg}", flush=True)


def pg_connect():
    return psycopg2.connect(
        host=PG_HOST,
        port=PG_PORT,
        dbname=PG_DB,
        user=PG_USER,
        password=PG_PASSWORD,
    )


def truncate_operational() -> None:
    """Wipe operational tables (cascades to feature tables via FKs)."""
    with pg_connect() as conn, conn.cursor() as cur:
        cur.execute(
            "TRUNCATE workers, stores, professions, shifts RESTART IDENTITY CASCADE"
        )
        conn.commit()
    log("Operational tables truncated (CASCADE).")


def truncate_features() -> None:
    with pg_connect() as conn, conn.cursor() as cur:
        cur.execute(
            "TRUNCATE worker_features, worker_store_features, "
            "worker_profession_features, worker_store_profession_features "
            "RESTART IDENTITY CASCADE"
        )
        conn.commit()
    log("Feature tables truncated.")


def write_jdbc(df: DataFrame, table: str) -> int:
    n = df.count()
    df.write.jdbc(
        url=JDBC_URL, table=table, mode="append", properties=JDBC_PROPS
    )
    log(f"  -> wrote {n:,} rows to PG table '{table}'")
    return n


def read_parquet(spark: SparkSession, name: str) -> DataFrame:
    path = str(DATA_DIR / f"{name}.parquet")
    df = spark.read.parquet(path)
    n = df.count()
    log(f"Read {name}.parquet: {n:,} rows, schema = {df.schema.simpleString()}")
    return df


def main() -> None:
    t_total = time.time()

    log(f"Project root: {PROJECT_ROOT}")
    log(f"Data dir:     {DATA_DIR}")
    log(f"JDBC jar:     {JDBC_JAR}  (exists={os.path.exists(JDBC_JAR)})")

    spark = (
        SparkSession.builder.appName("shift-scoring-offline-features")
        .config("spark.jars", JDBC_JAR)
        .config("spark.driver.extraClassPath", JDBC_JAR)
        .config("spark.sql.session.timeZone", "UTC")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    log("SparkSession ready.")

    # ----- Stage 1: load operational data ---------------------------------
    t_stage = time.time()
    truncate_operational()

    workers_df = read_parquet(spark, "workers")
    stores_df = read_parquet(spark, "stores")
    professions_df = read_parquet(spark, "professions")
    shifts_hist_df = read_parquet(spark, "shifts_history")
    outcomes_df = read_parquet(spark, "shift_outcomes")

    # Project + cast for shifts target schema
    shifts_to_load = shifts_hist_df.select(
        F.col("shift_id").cast("long"),
        F.col("store_id").cast("long"),
        F.col("profession_id").cast("long"),
        F.col("planned_start").cast("timestamp"),
        F.col("planned_payment").cast("double"),
        F.col("comment").cast("string"),
    )
    workers_to_load = workers_df.select(
        F.col("worker_id").cast("long"),
        F.col("full_name").cast("string"),
        F.col("phone").cast("string"),
        F.col("current_lat").cast("double"),
        F.col("current_lon").cast("double"),
        F.col("registration_date").cast("date"),
    )
    stores_to_load = stores_df.select(
        F.col("store_id").cast("long"),
        F.col("name").cast("string"),
        F.col("lat").cast("double"),
        F.col("lon").cast("double"),
        F.col("type").cast("string"),
    )
    professions_to_load = professions_df.select(
        F.col("profession_id").cast("long"),
        F.col("name").cast("string"),
    )

    log("Loading operational tables to PostgreSQL...")
    write_jdbc(workers_to_load, "workers")
    write_jdbc(stores_to_load, "stores")
    write_jdbc(professions_to_load, "professions")
    write_jdbc(shifts_to_load, "shifts")
    log(f"Stage 1 (load operational) took {time.time() - t_stage:.2f}s")

    # ----- Stage 2: feature aggregations ----------------------------------
    t_stage = time.time()
    log("Building joined frame: shift_outcomes + shifts...")

    joined = outcomes_df.join(
        shifts_hist_df.select(
            "shift_id", "store_id", "profession_id", "planned_start"
        ),
        on="shift_id",
        how="inner",
    )
    attended = joined.filter(F.col("attended") == F.lit(True))
    attended.cache()
    attended_count = attended.count()
    log(f"  attended==true rows: {attended_count:,}")

    # worker_features: ALL workers, including those with zero shifts
    log("Computing worker_features...")
    per_worker_agg = attended.groupBy("worker_id").agg(
        F.count(F.lit(1)).alias("shifts_total"),
        F.max(F.to_date("planned_start")).alias("last_active_date"),
    )
    worker_features = (
        workers_df.select("worker_id")
        .join(per_worker_agg, on="worker_id", how="left")
        .withColumn(
            "shifts_total",
            F.coalesce(F.col("shifts_total"), F.lit(0)).cast("int"),
        )
        .withColumn(
            "days_since_last_shift",
            F.when(
                F.col("last_active_date").isNull(), F.lit(999)
            ).otherwise(F.datediff(F.current_date(), F.col("last_active_date"))).cast("int"),
        )
        .select(
            "worker_id",
            "shifts_total",
            "days_since_last_shift",
            "last_active_date",
        )
    )

    # worker_store_features
    log("Computing worker_store_features...")
    ws = attended.groupBy("worker_id", "store_id").agg(
        F.count(F.lit(1)).alias("shifts_count")
    )
    w = Window.partitionBy("worker_id").orderBy(F.col("shifts_count").desc())
    worker_store_features = (
        ws.withColumn("rn", F.row_number().over(w))
        .withColumn("is_favorite", F.col("rn") == F.lit(1))
        .drop("rn")
        .select(
            F.col("worker_id").cast("long"),
            F.col("store_id").cast("long"),
            F.col("shifts_count").cast("int"),
            F.col("is_favorite").cast("boolean"),
        )
    )

    # worker_profession_features
    log("Computing worker_profession_features...")
    worker_profession_features = (
        attended.groupBy("worker_id", "profession_id")
        .agg(F.count(F.lit(1)).alias("shifts_count"))
        .select(
            F.col("worker_id").cast("long"),
            F.col("profession_id").cast("long"),
            F.col("shifts_count").cast("int"),
        )
    )

    # worker_store_profession_features
    log("Computing worker_store_profession_features...")
    worker_store_profession_features = (
        attended.groupBy("worker_id", "store_id", "profession_id")
        .agg(F.count(F.lit(1)).alias("shifts_count"))
        .select(
            F.col("worker_id").cast("long"),
            F.col("store_id").cast("long"),
            F.col("profession_id").cast("long"),
            F.col("shifts_count").cast("int"),
        )
    )
    log(f"Stage 2 (compute features) took {time.time() - t_stage:.2f}s")

    # ----- Stage 3: write features to PG ----------------------------------
    t_stage = time.time()
    truncate_features()
    log("Writing feature tables to PostgreSQL...")
    write_jdbc(worker_features, "worker_features")
    write_jdbc(worker_store_features, "worker_store_features")
    write_jdbc(worker_profession_features, "worker_profession_features")
    write_jdbc(
        worker_store_profession_features, "worker_store_profession_features"
    )
    log(f"Stage 3 (write features) took {time.time() - t_stage:.2f}s")

    # ----- Stage 4: quick stdout sanity preview ---------------------------
    log("Top-5 workers by shifts_total (preview):")
    worker_features.orderBy(F.col("shifts_total").desc()).show(5, truncate=False)

    attended.unpersist()
    spark.stop()
    log(f"Total wall time: {time.time() - t_total:.2f}s")
    log("Готово.")


if __name__ == "__main__":
    main()
