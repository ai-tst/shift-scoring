# Архитектура shift-scoring

## Задача

Маркетплейс гиг-занятости рассылает push-уведомления исполнителям о новых
сменах. Релевантность подбора напрямую влияет на CR закрываемости смены и на
стоимость одного успешного назначения. Сервис скоринга при создании смены
быстро возвращает вероятность `p(accept & close | worker, shift)`, которая
используется бэкендом платформы для ранжирования кандидатов.

Жёсткое требование: P99 latency < 200 мс, т.к. скоринг идёт в горячем пути
рассылки.

## Два контура: офлайн и онлайн

```
        ┌─────────────────── OFFLINE (batch, раз в сутки) ────────────────────┐
        │                                                                     │
        │  data/*.parquet ──► PySpark SQL ──► PostgreSQL feature store        │
        │  (cold storage,     (агрегации,     (worker_features,               │
        │   исторические      window funcs)    worker_store_features,         │
        │   смены и заказы)                    worker_profession_features,    │
        │                                      worker_store_profession_…)     │
        └─────────────────────────────────────────────────────────────────────┘

        ┌────────────────── ONLINE (синхронно на запрос) ─────────────────────┐
        │                                                                     │
        │  POST /score/online                                                 │
        │       │                                                             │
        │       ▼                                                             │
        │  FastAPI ─► lookup в feature store (PK index, ~1 мс на 4 таблицы)   │
        │       │                                                             │
        │       ▼                                                             │
        │  on-the-fly: distance_km, day_of_week, start_hour, personal_mention │
        │       │                                                             │
        │       ▼                                                             │
        │  RandomForest.predict_proba ─► score                                │
        │       │                                                             │
        │       ▼                                                             │
        │  log → request_logs (UUID, фичи JSONB, latency, model_version)      │
        └─────────────────────────────────────────────────────────────────────┘
```

## Фичи (10 шт.)

| #  | Признак                       | Природа              | Источник                                      |
|----|-------------------------------|----------------------|-----------------------------------------------|
| 1  | `shifts_in_store`             | pre-computed         | `worker_store_features.shifts_count`          |
| 2  | `shifts_in_profession`        | pre-computed         | `worker_profession_features.shifts_count`    |
| 3  | `shifts_in_store_profession`  | pre-computed         | `worker_store_profession_features.shifts_count` |
| 4  | `is_favorite_in_store`        | pre-computed         | `worker_store_features.is_favorite`           |
| 5  | `days_since_last_shift`       | pre-computed         | `worker_features.days_since_last_shift`       |
| 6  | `distance_km`                 | on-the-fly           | haversine(worker.lat/lon, store.lat/lon)      |
| 7  | `planned_payment`             | из payload смены     | `shifts.planned_payment`                      |
| 8  | `day_of_week`                 | on-the-fly           | `shifts.planned_start.weekday()`              |
| 9  | `start_hour`                  | on-the-fly           | `shifts.planned_start.hour`                   |
| 10 | `personal_mention`            | on-the-fly (regex)   | детектор упоминания работника в `comment`     |

**Pre-computed фичи** — это всё, что зависит от *истории* исполнителя
(счётчики смен в разрезах, recency). Их посчитать на каждый запрос было бы
дорого: суммирование по миллионам исторических смен на горячем пути —
гарантированный таймаут. Решение — материализованный feature store в
PostgreSQL, который пересчитывается батчом ночью.

**On-the-fly фичи** — это всё, что либо тривиально (`day_of_week`,
`start_hour` из `planned_start`), либо требует *обеих сторон пары*
(`distance_km` зависит от `(worker.lat/lon, store.lat/lon)` — закешировать
заранее на каждую пару невозможно: их 10^6+ × 10^4+), либо зависит от
свежего payload смены (`personal_mention` — текст комментария, который
менеджер только что ввёл).

Порядок столбцов в `FEATURE_COLUMNS` (`src/ml/features.py`) — единая правда
для train и для inference; рассинхронизация даст молчаливое деградирование
качества, поэтому константа импортируется обоими путями.

## Pre-computed feature store: паттерн

```
worker_features                                    PRIMARY KEY (worker_id)
  ├─ shifts_total
  ├─ days_since_last_shift
  └─ last_active_date

worker_store_features                              PRIMARY KEY (worker_id, store_id)
  ├─ shifts_count
  └─ is_favorite

worker_profession_features                         PRIMARY KEY (worker_id, profession_id)
  └─ shifts_count

worker_store_profession_features                   PRIMARY KEY (worker_id, store_id, profession_id)
  └─ shifts_count
```

Все 4 таблицы — lookup по PK индексу. Один POST `/score/online` делает
ровно 4 точечных SELECT по btree-индексу + 1 SELECT по `shifts` и `workers`
для payload смены и координат исполнителя. Это ~единицы мс суммарно на
PostgreSQL и оставляет с запасом весь бюджет на инференс модели и сериализацию.

Альтернативы, которые не выбраны:

- **Materialized view с автообновлением** — не подходит: REFRESH блокирующий
  и тяжёлый, а инкрементального refresh для агрегатов в PG нет.
- **Redis** — оверкилл для скоупа лабы: индексный лукап в PG по PK даёт ту
  же latency без дополнительного сервиса в стэке.
- **Считать всё on-the-fly через оконные функции** — N+1 проблема при батч-
  скоринге, плюс невозможность гарантировать P99 при росте истории.

## Почему PySpark для офлайн

- Объём истории смен растёт линейно по времени. На горизонте года это
  десятки-сотни миллионов строк → одна машина и pandas перестанут вмещать
  данные в RAM.
- Spark SQL изначально написан для оконных агрегаций ровно такого вида
  (`PARTITION BY worker_id, store_id ORDER BY planned_start`), которые
  нужны для счётчиков смен.
- Параллелизм даёт линейный speedup при добавлении воркеров — для лабы это
  локальный режим, но та же кодовая база масштабируется до кластера без
  переписывания.

## Почему PostgreSQL для онлайн

- ACID и FK-целостность нужны для операционных таблиц (`workers`, `shifts`,
  `stores`), и держать их в отдельном хранилище от feature store — лишняя
  сложность синхронизации.
- Lookup по PK даёт стабильно <1 мс latency при разогретом cache; для P99
  бюджета в 200 мс это запас в 2 порядка.
- JSONB для `request_logs.features` — гибкая схема логов: добавление новой
  фичи не требует миграции таблицы логов.
- Один сервис вместо двух (PG + Redis / PG + KV) — меньше точек отказа в
  учебном проекте.

## Версионирование модели

- В `src/ml/metrics.json` сохраняется поле `model_version` (`v1.0.0`),
  которое модель экспонирует в `/health` и пишется в `request_logs` для
  каждого запроса.
- Артефакт модели — `src/ml/model.pkl`, фиксированный порядок фичей —
  `src/ml/feature_columns.json`, метрики — `src/ml/metrics.json`. Эти три
  файла составляют neпрерывный «контракт» одной версии.
- Перевыпуск модели = бамп `model_version` в `train.py`, новый pkl,
  свежий `metrics.json`. Запись фичей в `request_logs` как JSONB вместе с
  `model_version` позволяет позже оффлайн-валидировать качество новой
  версии на реальном трафике (replay) без A/B на проде.
- Логика инференса (`src/api/scoring.py`) загружает модель один раз при
  старте процесса; смена версии = рестарт uvicorn.
