# shift-scoring

ML-сервис скоринга пар `(worker, shift)` для маркетплейса гиг-занятости
(Яндекс Смена-like). При создании смены сервис за < 200 мс P99 возвращает
вероятность того, что данный исполнитель примет смену и успешно её закроет.
Платформа использует скор для ранжирования исполнителей при рассылке
push-уведомлений; целевая бизнес-метрика — CR закрываемости смен.

Архитектурно проект разделён на офлайн (тяжёлые пересчёты на PySpark, запись
агрегатов в feature store) и онлайн (FastAPI, lookup по PK в PostgreSQL,
on-the-fly расчёт легких фичей по запросу).

## Архитектура

```
                    OFFLINE (раз в сутки)                  ONLINE (per request)

  data/*.parquet ──► PySpark ──► PostgreSQL                POST /score/online
   (cold store)      aggregates  worker_features                 │
                                 worker_store_features           ▼
                                 worker_profession_features  FastAPI ── lookup ──► PostgreSQL
                                 worker_store_prof_features     │      (PK index)   feature store
                                                                ▼
                                                          on-the-fly:
                                                          distance_km,
                                                          day_of_week,
                                                          personal_mention
                                                                │
                                                                ▼
                                                          RandomForest.predict_proba
                                                                │
                                                                ▼
                                                          score + log → request_logs (JSONB)
```

## Стек

- **API:** FastAPI + uvicorn
- **Горячее хранилище:** PostgreSQL (feature store, операционные таблицы, логи)
- **Холодное хранилище:** Apache Parquet
- **Офлайн-расчёты:** PySpark 3.5
- **Модель:** scikit-learn `RandomForestClassifier`
- **Тесты:** pytest

## Структура

```
shift-scoring/
├── src/
│   ├── api/              # FastAPI: main, schemas, scoring, db, logger
│   ├── db/               # init_db.py, schema.sql
│   ├── offline/          # compute_features.py (PySpark)
│   ├── ml/               # train.py, features.py, model.pkl, metrics.json
│   └── generate_data.py  # синтетика → data/*.parquet
├── scripts/              # run_pipeline.sh, run_api.sh, start_all.sh, stop_all.sh
├── tests/                # интеграционные pytest-тесты
├── docs/architecture.md
└── requirements.txt
```

## Endpoints

| Метод | URL                    | Описание                                                  |
|-------|------------------------|-----------------------------------------------------------|
| GET   | `/health`              | Статус сервиса, версия модели, доступность БД             |
| POST  | `/score/online`        | Скор одной пары `(worker_id, shift_id)`                   |
| POST  | `/score/batch`         | Скоринг батча пар (одним запросом)                        |
| GET   | `/features/{worker_id}`| Pre-computed worker-фичи из feature store                 |

### Примеры

```bash
curl -s localhost:8000/health
# {"status":"ok","model_version":"v1.0.0","db":"ok"}

curl -s -X POST localhost:8000/score/online \
  -H 'Content-Type: application/json' \
  -d '{"worker_id": 42, "shift_id": 1001}'
# {"worker_id":42,"shift_id":1001,"score":0.78,
#  "features_used":{"distance_km":3.4,"planned_payment":1800.0, ...},
#  "latency_ms":12}

curl -s -X POST localhost:8000/score/batch \
  -H 'Content-Type: application/json' \
  -d '{"pairs":[{"worker_id":42,"shift_id":1001},{"worker_id":43,"shift_id":1001}]}'
# {"results":[{"worker_id":42,"shift_id":1001,"score":0.78},
#             {"worker_id":43,"shift_id":1001,"score":0.41}]}

curl -s localhost:8000/features/42
# {"worker_id":42,"shifts_total":17,"days_since_last_shift":3,"last_active_date":"2026-05-08"}
```

## Quick start

```bash
source venv/bin/activate
./scripts/run_pipeline.sh   # generate_data → init_db → compute_features → train
./scripts/run_api.sh        # uvicorn 0.0.0.0:8000
pytest tests/ -v            # интеграционные тесты
```

## Метрики модели

Версия `v1.0.0`, RandomForestClassifier, 10 фичей, train/test = 40000 / 10000.

| Метрика             | Значение |
|---------------------|----------|
| ROC AUC             | 0.7211   |
| Precision@10        | 0.8820   |
| Recall              | 0.7438   |
| F1                  | 0.7582   |
| Positive rate       | 0.6565   |
| Время обучения      | 3.73 с   |

Топ-3 признака по важности: `distance_km` (0.49), `planned_payment` (0.16),
`days_since_last_shift` (0.14). Полный JSON — `src/ml/metrics.json`.

## Логирование

Каждый запрос к `/score/online` и каждая строка `/score/batch` логируется в
таблицу `request_logs`:

```sql
CREATE TABLE request_logs (
    id             BIGSERIAL PRIMARY KEY,
    request_id     UUID,
    worker_id      BIGINT,
    shift_id       BIGINT,
    score          DOUBLE PRECISION,
    features       JSONB,         -- весь вектор фичей в момент скоринга
    model_version  VARCHAR(32),
    latency_ms     INTEGER,
    created_at     TIMESTAMPTZ DEFAULT now()
);
```

Сохранение фичей в `JSONB` позволяет восстановить полный контекст любого
скора задним числом — для дебага, оффлайн-валидации сдвига распределений и
переобучения на реальном трафике. Индексы: по `created_at` и по `worker_id`.

## Как поднять с нуля

```bash
# 1. PostgreSQL
sudo systemctl start postgresql
sudo -u postgres psql -c "CREATE USER shift_user WITH PASSWORD 'shift123';"
sudo -u postgres psql -c "CREATE DATABASE shift_scoring OWNER shift_user;"

# 2. venv и зависимости
cd ~/shift-scoring
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Pipeline: данные → схема → фичи → модель
./scripts/run_pipeline.sh

# 4. API
./scripts/run_api.sh

# 5. Проверка
curl -s localhost:8000/health
pytest tests/ -v
```

Репозиторий: <https://github.com/ai-tst/shift-scoring>.
