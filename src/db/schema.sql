-- Операционные таблицы
CREATE TABLE workers (
    worker_id           BIGINT PRIMARY KEY,
    full_name           VARCHAR(255),
    phone               VARCHAR(32),
    current_lat         DOUBLE PRECISION,
    current_lon         DOUBLE PRECISION,
    registration_date   DATE
);

CREATE TABLE stores (
    store_id    BIGINT PRIMARY KEY,
    name        VARCHAR(255),
    lat         DOUBLE PRECISION,
    lon         DOUBLE PRECISION,
    type        VARCHAR(64)
);

CREATE TABLE professions (
    profession_id   BIGINT PRIMARY KEY,
    name            VARCHAR(128)
);

CREATE TABLE shifts (
    shift_id        BIGINT PRIMARY KEY,
    store_id        BIGINT REFERENCES stores(store_id),
    profession_id   BIGINT REFERENCES professions(profession_id),
    planned_start   TIMESTAMP,
    planned_payment DOUBLE PRECISION,
    comment         TEXT,
    status          VARCHAR(16) DEFAULT 'open',
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_shifts_store      ON shifts(store_id);
CREATE INDEX idx_shifts_profession ON shifts(profession_id);

-- Feature store
CREATE TABLE worker_features (
    worker_id             BIGINT PRIMARY KEY REFERENCES workers(worker_id),
    shifts_total          INT DEFAULT 0,
    days_since_last_shift INT,
    last_active_date      DATE,
    updated_at            TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE worker_store_features (
    worker_id    BIGINT REFERENCES workers(worker_id),
    store_id     BIGINT REFERENCES stores(store_id),
    shifts_count INT,
    is_favorite  BOOLEAN DEFAULT false,
    updated_at   TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (worker_id, store_id)
);

CREATE TABLE worker_profession_features (
    worker_id      BIGINT REFERENCES workers(worker_id),
    profession_id  BIGINT REFERENCES professions(profession_id),
    shifts_count   INT,
    updated_at     TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (worker_id, profession_id)
);

CREATE TABLE worker_store_profession_features (
    worker_id      BIGINT REFERENCES workers(worker_id),
    store_id       BIGINT REFERENCES stores(store_id),
    profession_id  BIGINT REFERENCES professions(profession_id),
    shifts_count   INT,
    updated_at     TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (worker_id, store_id, profession_id)
);

-- Логирование
CREATE TABLE request_logs (
    id             BIGSERIAL PRIMARY KEY,
    request_id     UUID,
    worker_id      BIGINT,
    shift_id       BIGINT,
    score          DOUBLE PRECISION,
    features       JSONB,
    model_version  VARCHAR(32),
    latency_ms     INTEGER,
    created_at     TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_request_logs_created ON request_logs(created_at);
CREATE INDEX idx_request_logs_worker  ON request_logs(worker_id);
