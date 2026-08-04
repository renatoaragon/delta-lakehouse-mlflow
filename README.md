# delta-lakehouse-mlflow

A medallion lakehouse on **Delta Lake** with an **MLflow**-tracked churn model,
over synthetic subscription-SaaS product-analytics data. It runs end to end on a
laptop, with no cloud account.

> Built in the open, one reviewed stage at a time. The data is synthetic; the
> architecture is the same medallion plus MLflow pattern used on production
> lakehouses.

## The idea

Raw product events answer no question on their own. The medallion pattern earns
trust in stages: **bronze** keeps the raw truth, **silver** makes it clean and
conformed, **gold** turns it into questions you can answer. On top of gold sits
one honest ML use case, churn, tracked in MLflow so the model is reproducible,
comparable and registerable, not a notebook that ran once.

## Architecture

```
 event generator        Delta Lake (medallion)                 MLflow
 ┌──────────────┐   ┌─────────┐  ┌─────────┐  ┌─────────┐   ┌──────────────┐
 │ signups      │   │ bronze  │  │ silver  │  │ gold    │   │ experiments  │
 │ logins       │──▶│ raw,    │─▶│ clean,  │─▶│ features│──▶│ + model      │
 │ feature use  │   │ append  │  │ deduped │  │ + KPIs  │   │   registry   │
 │ sub changes  │   │ only    │  │ typed   │  │         │   │ (churn)      │
 └──────────────┘   └─────────┘  └─────────┘  └─────────┘   └──────────────┘
```

## Stack, and why

- **Delta Lake**: ACID tables on plain files. Schema enforcement, time travel and
  `MERGE`. The open table format behind the lakehouse.
- **PySpark**: the transforms, written as pure `DataFrame -> DataFrame` stages.
- **MLflow**: experiment tracking and a model registry, so the churn model is
  reproducible and versioned instead of a one-off run.
- **scikit-learn**: the churn classifier, trained on the gold feature table.

## The layers

- **Bronze**: raw events exactly as received, plus ingest metadata. Append only,
  never edited. The audit floor you can always fall back to.
- **Silver**: one row per real event, deduplicated and typed, with a conformed
  view of users and subscriptions.
- **Gold**: business tables. Activity and retention features per user, and the
  headline KPIs (active users, churn rate, recurring revenue).
- **ML**: a churn classifier over the gold features, logged to MLflow (params,
  metrics, model) and promotable through the registry.

## Roadmap (built in stages)

- [x] 1. Scaffold, synthetic event generator, bronze ingest, CI
- [x] 2. Silver: clean, deduplicate, conform
- [x] 3. Gold: features and KPI marts
- [x] 4. MLflow: churn model, tracking and registry
- [x] 5. End-to-end pipeline and write-up

## Running locally

Each stage lands with its own commands as it is built. You will need Python 3.11
and a JDK (17 recommended) for Spark.

```bash
pip install -r requirements.txt
```

### Stage 1: generate events and land the bronze table

```bash
# 1. Generate synthetic events (deterministic, seeded) as JSON lines.
PYTHONPATH=src python -m lakehouse.generate --users 200 --days 60 --out lakehouse_data/raw/events.jsonl

# 2. Ingest the raw events into the append-only bronze Delta table.
PYTHONPATH=src python -m lakehouse.bronze --raw lakehouse_data/raw --bronze lakehouse_data/bronze/events
```

The first Spark run downloads the Delta jars automatically. Bronze keeps the raw
columns untouched and adds `_ingested_at` and `_source_file`.

### Stage 2: build the silver table

```bash
PYTHONPATH=src python -m lakehouse.silver --bronze lakehouse_data/bronze/events --silver lakehouse_data/silver/events
```

Silver types `event_time` to a timestamp, keeps only valid events, and
deduplicates to one row per `event_id`. The write is an idempotent Delta `MERGE`,
so rebuilding from the same bronze never double-counts.

### Stage 3: build the gold marts

```bash
PYTHONPATH=src python -m lakehouse.gold --silver lakehouse_data/silver/events \
  --features lakehouse_data/gold/user_features --kpis lakehouse_data/gold/kpis
```

Gold produces `user_features` (one row per user: activity, subscription state and
a churn label, the table the ML stage trains on) and `kpis` (users, subscribers,
churn rate, recurring revenue). It is a full recompute from silver, so the marts
are always a pure function of the clean events.

### Stage 4: train the churn model, tracked in MLflow

```bash
PYTHONPATH=src python -m lakehouse.churn_model --features lakehouse_data/gold/user_features
mlflow ui   # then open http://localhost:5000 to compare runs
```

The model (a scikit-learn pipeline: scale numeric, one-hot categorical, random
forest) trains on the subscriber rows of `user_features` and predicts churn. Each
run logs its params, metrics (accuracy, precision, recall, F1, ROC AUC) and the
fitted model to MLflow, so runs are reproducible and comparable. With a
database-backed tracking store, the logged model is promotable through the model
registry.

On leakage, stated plainly: this is a demonstration. In production the features
would be computed as of a cutoff before the churn event, so the model never sees
the future. Here the pipeline stays simple; the point is the tracked, comparable,
registerable modelling workflow.

### The whole thing in one command

```bash
PYTHONPATH=src python -m lakehouse.pipeline --users 200 --days 60
```

This generates events and runs bronze, silver, gold and the churn model in order,
printing the row counts at each layer and the model's run. It is the medallion
end to end, the shape you would put behind a scheduler.

## Design principles

Tools are the most disposable part of data engineering. Delta Lake, PySpark,
MLflow, the classifier itself, any of them could be replaced next year without
changing what this project is. What lasts is the shape: a medallion that earns
trust in stages, layers that are pure functions of the layer below, idempotent
writes that are safe to schedule and retry, and modelling that is tracked instead
of run once. An architecture with those properties outlives the stack that
implements it, so the notes below are about decisions, not the libraries in the
imports.

That shape is not unique to this repo; it is how I build data platforms. The same
medallion flow is what
[airflow-retail-orchestration](https://github.com/renatoaragon/airflow-retail-orchestration)
schedules end to end, and the ingestion patterns that land a clean bronze are the
ones worked out in
[spark-retail-etl](https://github.com/renatoaragon/spark-retail-etl) for batch and
[kafka-retail-streaming](https://github.com/renatoaragon/kafka-retail-streaming)
for streaming. This project is where those pieces meet: storage, transformation,
and a tracked model on top.

## Design notes

The decisions this repo makes on purpose:

- **Medallion, not one big transform.** Each layer has one job and can be rebuilt
  from the layer below, so a bug in gold never means re-ingesting raw.
- **Explicit schema at bronze.** A drifting or malformed source fails loudly
  instead of being inferred differently from one run to the next.
- **Idempotent silver.** The write is a Delta `MERGE` on `event_id`, so a re-run
  never double-counts. That is the property that makes a pipeline safe to
  schedule and safe to retry.
- **Full-recompute gold.** The marts are a pure function of silver, so there is
  nothing to reconcile and the numbers are always explainable.
- **Tracked ML, not a one-off notebook.** Every model run is logged with its
  params, metrics and the fitted model, so runs are comparable and the winner is
  promotable through the registry.
- **Honest about scope.** The data is synthetic and the churn model is a
  demonstration (the leakage caveat is stated where it matters), so the repo
  shows the engineering and the judgement, not a production predictor.

## License

MIT, see [LICENSE](LICENSE).
