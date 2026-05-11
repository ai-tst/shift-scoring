# shift-scoring

ML-система скоринга пар "исполнитель-смена" для платформы гиг-занятости (Лаб 2.2 по дисциплине БД).

При создании смены сервис возвращает скор — вероятность того, что данный исполнитель примет смену и успешно её закроет. Платформа использует скор для ранжирования исполнителей при рассылке предложений.

## Стек

- **API:** FastAPI + uvicorn
- **Горячее хранилище:** PostgreSQL
- **Холодное хранилище:** Apache Parquet
- **Аналитический слой:** PySpark
- **Модель:** scikit-learn RandomForestClassifier

## Quick start

```bash
source venv/bin/activate
./scripts/run_pipeline.sh   # generate → init_db → features → train
./scripts/run_api.sh         # uvicorn 0.0.0.0:8000
curl localhost:8000/health
```

Подробности — в `docs/architecture.md`.
