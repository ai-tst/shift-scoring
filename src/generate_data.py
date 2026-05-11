"""Synthetic data generator for the shift-scoring ML project.

Generates 5 parquet files in ~/shift-scoring/data/:
    workers.parquet, stores.parquet, professions.parquet,
    shifts_history.parquet, shift_outcomes.parquet

Domain: gig-economy marketplace for short retail shifts (cashier, loader, etc.).
All distributions are seeded (seed=42) for reproducibility.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
SEED = 42
N_WORKERS = 5_000
N_STORES = 50
N_PROFESSIONS = 20
N_SHIFTS = 50_000

# Moscow geo center
MOSCOW_LAT = 55.7558
MOSCOW_LON = 37.6173
GEO_SPREAD = 0.30  # +/- degrees max

# Output directory
DATA_DIR = Path.home() / "shift-scoring" / "data"

# Pre-defined domain dictionaries
STORE_CHAINS = [
    ("Пятёрочка", "grocery"),
    ("Магнит", "grocery"),
    ("Перекрёсток", "grocery"),
    ("ВкусВилл", "grocery"),
    ("Дикси", "convenience"),
    ("Лента", "hypermarket"),
    ("Ашан", "hypermarket"),
    ("Метро", "hypermarket"),
    ("Окей", "hypermarket"),
    ("Глобус", "hypermarket"),
    ("Азбука Вкуса", "deli"),
    ("Мираторг", "deli"),
    ("Бахетле", "deli"),
    ("Spar", "grocery"),
    ("Billa", "grocery"),
    ("Магнолия", "convenience"),
    ("Верный", "convenience"),
    ("ЯрмаркА", "convenience"),
    ("Красное и Белое", "convenience"),
    ("Бристоль", "convenience"),
]

PROFESSIONS = [
    "кассир",
    "грузчик",
    "фасовщик",
    "продавец-консультант",
    "мерчандайзер",
    "уборщик",
    "комплектовщик",
    "приёмщик товара",
    "оператор склада",
    "пекарь",
    "повар",
    "кондитер",
    "контролёр зала",
    "охранник",
    "разнорабочий",
    "промоутер",
    "сборщик заказов",
    "курьер",
    "стажёр торгового зала",
    "помощник пекаря",
]

GENERIC_COMMENTS = [
    "",
    "",
    "",
    "",
    "требуется кассир на вечер",
    "ночная смена, доплата 10%",
    "работа на кассе самообслуживания",
    "разгрузка фуры утром",
    "выкладка товара на полки",
    "уборка зала после закрытия",
    "приём поставки, опыт желателен",
    "помощь в зоне фреш",
    "комплектация интернет-заказов",
    "промо-акция выходного дня",
    "",
    "",
    "",
    "",
    "",
    "",
]


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorised great-circle distance in km."""
    R = 6371.0
    lat1r = np.radians(lat1)
    lat2r = np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# -----------------------------------------------------------------------------
# Generators
# -----------------------------------------------------------------------------
def generate_workers(rng: np.random.Generator, faker: Faker) -> pd.DataFrame:
    """5 000 workers. 20% 'active' (registered >6 months ago, tighter geo).

    'active' workers will later receive a disproportionate share of successful shifts.
    """
    today = datetime(2026, 5, 11)
    n_active = int(N_WORKERS * 0.20)
    n_regular = N_WORKERS - n_active

    # Registration dates
    active_days_ago = rng.integers(low=181, high=730, size=n_active)
    regular_days_ago = rng.integers(low=0, high=365, size=n_regular)
    reg_days = np.concatenate([active_days_ago, regular_days_ago])
    reg_dates = np.array([today - timedelta(days=int(d)) for d in reg_days])

    # Coordinates — active are tighter clustered around Moscow center
    active_lat = MOSCOW_LAT + rng.normal(0, 0.08, n_active)
    active_lon = MOSCOW_LON + rng.normal(0, 0.10, n_active)
    regular_lat = MOSCOW_LAT + rng.uniform(-GEO_SPREAD, GEO_SPREAD, n_regular)
    regular_lon = MOSCOW_LON + rng.uniform(-GEO_SPREAD, GEO_SPREAD, n_regular)
    lat = np.concatenate([active_lat, regular_lat])
    lon = np.concatenate([active_lon, regular_lon])

    # Names and phones (Faker is seeded separately)
    full_names = [faker.name() for _ in range(N_WORKERS)]
    phones = [faker.phone_number() for _ in range(N_WORKERS)]

    is_active = np.concatenate([np.ones(n_active, dtype=bool), np.zeros(n_regular, dtype=bool)])

    df = pd.DataFrame(
        {
            "worker_id": np.arange(1, N_WORKERS + 1, dtype=np.int64),
            "full_name": full_names,
            "phone": phones,
            "current_lat": lat.astype(np.float64),
            "current_lon": lon.astype(np.float64),
            "registration_date": reg_dates,
            "_is_active": is_active,  # private — drop before saving
        }
    )
    # Shuffle so id order doesn't trivially encode activity
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df["worker_id"] = np.arange(1, N_WORKERS + 1, dtype=np.int64)
    return df


def generate_stores(rng: np.random.Generator) -> pd.DataFrame:
    """50 stores in Moscow area."""
    chains = [STORE_CHAINS[i % len(STORE_CHAINS)] for i in range(N_STORES)]
    names = [f"{chain} #{i + 1}" for i, (chain, _) in enumerate(chains)]
    types = [t for (_, t) in chains]
    lat = MOSCOW_LAT + rng.uniform(-GEO_SPREAD, GEO_SPREAD, N_STORES)
    lon = MOSCOW_LON + rng.uniform(-GEO_SPREAD, GEO_SPREAD, N_STORES)
    return pd.DataFrame(
        {
            "store_id": np.arange(1, N_STORES + 1, dtype=np.int64),
            "name": names,
            "lat": lat,
            "lon": lon,
            "type": types,
        }
    )


def generate_professions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "profession_id": np.arange(1, N_PROFESSIONS + 1, dtype=np.int64),
            "name": PROFESSIONS[:N_PROFESSIONS],
        }
    )


def generate_shifts(
    rng: np.random.Generator,
    workers_df: pd.DataFrame,
) -> pd.DataFrame:
    """50 000 shifts uniformly over last 180 days.

    Comments: 95% generic/empty, 5% mention a specific worker (name or last 4 phone digits).
    The mentioned worker is stored in a private column `_mentioned_worker_id`.
    """
    today = datetime(2026, 5, 11)
    start = today - timedelta(days=180)
    seconds_range = int(180 * 24 * 3600)
    offsets = rng.integers(low=0, high=seconds_range, size=N_SHIFTS)
    planned_start = np.array([start + timedelta(seconds=int(s)) for s in offsets])

    store_ids = rng.integers(1, N_STORES + 1, size=N_SHIFTS)
    profession_ids = rng.integers(1, N_PROFESSIONS + 1, size=N_SHIFTS)

    # Truncated normal payment
    raw = rng.normal(4500, 1000, size=N_SHIFTS)
    payments = np.clip(raw, 2000, 8000).round(0).astype(np.int64)

    # Comments — 95% generic, 5% personal mention
    is_personal = rng.random(N_SHIFTS) < 0.05
    mentioned_worker_ids = np.zeros(N_SHIFTS, dtype=np.int64)
    comments = []
    worker_names = workers_df["full_name"].values
    worker_phones = workers_df["phone"].values

    # Pre-pick generic comments
    generic_idx = rng.integers(0, len(GENERIC_COMMENTS), size=N_SHIFTS)

    for i in range(N_SHIFTS):
        if is_personal[i]:
            w_idx = int(rng.integers(0, len(workers_df)))
            w_id = int(workers_df.iloc[w_idx]["worker_id"])
            mentioned_worker_ids[i] = w_id
            if rng.random() < 0.5:
                comments.append(f"спрашивать {worker_names[w_idx]}")
            else:
                phone = worker_phones[w_idx]
                # Extract last 4 digits
                digits = "".join(ch for ch in phone if ch.isdigit())
                last4 = digits[-4:] if len(digits) >= 4 else digits
                comments.append(f"требуется человек, тел. ...{last4}")
        else:
            comments.append(GENERIC_COMMENTS[generic_idx[i]])

    return pd.DataFrame(
        {
            "shift_id": np.arange(1, N_SHIFTS + 1, dtype=np.int64),
            "store_id": store_ids.astype(np.int64),
            "profession_id": profession_ids.astype(np.int64),
            "planned_start": pd.to_datetime(planned_start),
            "planned_payment": payments,
            "comment": comments,
            "_mentioned_worker_id": mentioned_worker_ids,
        }
    )


def generate_outcomes(
    rng: np.random.Generator,
    workers_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    shifts_df: pd.DataFrame,
) -> pd.DataFrame:
    """For each shift, pick exactly one worker and compute (accepted, attended, success).

    Pareto: top 20% active workers receive ~60% of all assignments biased toward success.
    Scoring uses store/profession history counts, distance, payment, personal_mention.
    """
    n_shifts = len(shifts_df)
    active_mask = workers_df["_is_active"].values
    active_ids = workers_df.loc[active_mask, "worker_id"].values
    regular_ids = workers_df.loc[~active_mask, "worker_id"].values

    # Step 1: assign worker per shift — 60% from active pool, 40% from regular
    pick_from_active = rng.random(n_shifts) < 0.60
    assigned = np.where(
        pick_from_active,
        rng.choice(active_ids, size=n_shifts, replace=True),
        rng.choice(regular_ids, size=n_shifts, replace=True),
    )

    # If personal_mention is set, FORCE the assigned worker to be the mentioned one
    mentioned = shifts_df["_mentioned_worker_id"].values
    forced = mentioned > 0
    assigned = np.where(forced, mentioned, assigned)

    # Step 2: build worker lookup arrays for vectorised scoring
    w_lookup = workers_df.set_index("worker_id")[["current_lat", "current_lon", "_is_active"]]
    w_lat = w_lookup.loc[assigned, "current_lat"].values
    w_lon = w_lookup.loc[assigned, "current_lon"].values
    w_active = w_lookup.loc[assigned, "_is_active"].values.astype(np.int8)

    s_lookup = stores_df.set_index("store_id")[["lat", "lon"]]
    s_lat = s_lookup.loc[shifts_df["store_id"].values, "lat"].values
    s_lon = s_lookup.loc[shifts_df["store_id"].values, "lon"].values

    dist_km = _haversine_km(w_lat, w_lon, s_lat, s_lon)

    # Step 3: rolling history counters (chronological pass)
    # shifts_in_store[worker, store] and shifts_in_profession[worker, profession]
    # Cap features to avoid runaway scale.
    order = np.argsort(shifts_df["planned_start"].values, kind="stable")

    store_ids_arr = shifts_df["store_id"].values
    prof_ids_arr = shifts_df["profession_id"].values

    store_hist = {}  # (worker_id, store_id) -> count
    prof_hist = {}  # (worker_id, profession_id) -> count
    shifts_in_store = np.zeros(n_shifts, dtype=np.int32)
    shifts_in_profession = np.zeros(n_shifts, dtype=np.int32)

    # We need success/attended later to "really" increment history, but for a simpler
    # synthetic dataset we'll increment history on every assignment regardless of outcome.
    # We compute outcomes per-row using current history state.
    payment_arr = shifts_df["planned_payment"].values
    is_personal_arr = (mentioned > 0).astype(np.int8)

    accepted = np.zeros(n_shifts, dtype=bool)
    attended = np.zeros(n_shifts, dtype=bool)
    success = np.zeros(n_shifts, dtype=bool)

    # Pre-roll noise vectors
    noise_a = rng.normal(0, 0.5, n_shifts)
    noise_t = rng.normal(0, 0.4, n_shifts)
    noise_s = rng.normal(0, 0.4, n_shifts)

    # Cascade biases tuned so:
    #   P(accept)  ~ 90%
    #   P(attend|accept) ~ 90%   ->  P(attend)  ~ 81%
    #   P(success|attend) ~ 87%  ->  P(success) ~ 70%
    BIAS_A = 3.6
    BIAS_T = 2.8
    BIAS_S = 2.6

    for idx_pos, i in enumerate(order):
        w = int(assigned[i])
        st = int(store_ids_arr[i])
        pr = int(prof_ids_arr[i])

        h_store = store_hist.get((w, st), 0)
        h_prof = prof_hist.get((w, pr), 0)
        shifts_in_store[i] = h_store
        shifts_in_profession[i] = h_prof

        # Logit components shared across the cascade (only the bias term changes per stage)
        base = (
            0.18 * min(h_store, 10)
            + 0.10 * min(h_prof, 20)
            - 0.06 * min(dist_km[i], 40.0)
            + 0.00025 * (payment_arr[i] - 4500)
            + 0.9 * is_personal_arr[i]
            + 0.6 * w_active[i]
        )
        p_accept = _sigmoid(BIAS_A + base + noise_a[idx_pos])
        if rng.random() < p_accept:
            accepted[i] = True
            p_attend = _sigmoid(BIAS_T + base + noise_t[idx_pos])
            if rng.random() < p_attend:
                attended[i] = True
                p_success = _sigmoid(BIAS_S + base + noise_s[idx_pos])
                if rng.random() < p_success:
                    success[i] = True

        # Always update history (real platforms accumulate exposure regardless of outcome,
        # and for downstream training we want a non-zero history for many pairs).
        store_hist[(w, st)] = h_store + 1
        prof_hist[(w, pr)] = h_prof + 1

    return pd.DataFrame(
        {
            "shift_id": shifts_df["shift_id"].values,
            "worker_id": assigned.astype(np.int64),
            "accepted": accepted,
            "attended": attended,
            "shift_success": success,
        }
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    faker = Faker("ru_RU")
    Faker.seed(SEED)

    print("[1/5] Generating workers...")
    workers = generate_workers(rng, faker)
    print(f"      {len(workers):,} rows; active={int(workers['_is_active'].sum()):,}")

    print("[2/5] Generating stores...")
    stores = generate_stores(rng)
    print(f"      {len(stores):,} rows")

    print("[3/5] Generating professions...")
    professions = generate_professions()
    print(f"      {len(professions):,} rows")

    print("[4/5] Generating shifts...")
    shifts = generate_shifts(rng, workers)
    n_personal = int((shifts["_mentioned_worker_id"] > 0).sum())
    print(f"      {len(shifts):,} rows; personal_mention={n_personal:,} ({n_personal / len(shifts):.1%})")

    print("[5/5] Generating outcomes...")
    outcomes = generate_outcomes(rng, workers, stores, shifts)
    succ_rate = outcomes["shift_success"].mean()
    acc_rate = outcomes["accepted"].mean()
    att_rate = outcomes["attended"].mean()
    print(f"      accepted={acc_rate:.1%}  attended={att_rate:.1%}  success={succ_rate:.1%}")

    # Pareto check
    active_ids = set(workers.loc[workers["_is_active"], "worker_id"].tolist())
    n_succ = int(outcomes["shift_success"].sum())
    n_succ_active = int(outcomes.loc[outcomes["shift_success"], "worker_id"].isin(active_ids).sum())
    pareto = n_succ_active / max(n_succ, 1)
    print(f"      Pareto: active workers (20%) -> {pareto:.1%} of successes")

    # Drop private columns before persisting
    workers_out = workers.drop(columns=["_is_active"])
    shifts_out = shifts.drop(columns=["_mentioned_worker_id"])

    # Save parquet
    print("Saving parquet files to", DATA_DIR)
    workers_out.to_parquet(DATA_DIR / "workers.parquet", index=False)
    stores.to_parquet(DATA_DIR / "stores.parquet", index=False)
    professions.to_parquet(DATA_DIR / "professions.parquet", index=False)
    shifts_out.to_parquet(DATA_DIR / "shifts_history.parquet", index=False)
    outcomes.to_parquet(DATA_DIR / "shift_outcomes.parquet", index=False)
    print("Done.")


if __name__ == "__main__":
    main()
