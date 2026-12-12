# E-commerce Recommendation Platform Implementation Plan

> **For agentic workers** Use superpowers:executing-plans to follow tasks in order. Track progress with checkboxes and use test-driven development for code changes.

**Goal:** Build a batch training pipeline and a streaming recommendation pipeline connected by a versioned PyTorch Two Tower model.

**Architecture:** Prepare review and product data locally, then run equivalent ETL with Glue and query it with Athena. Train and evaluate locally, publish a versioned model bundle, and consume simulated events to update recommendations through Kinesis, Lambda and DynamoDB. Serve results with FastAPI.

**Tech Stack:** Python, pandas, PyArrow, PySpark, PyTorch, NumPy, scikit-learn, pytest, FastAPI, Docker, AWS S3, Glue, Athena, Kinesis, Lambda, DynamoDB, GitHub Actions.

**Spec:** .doc/design.md

## Global Constraints

- Write project documentation, comments and user-facing messages in English.
- Preserve raw data and record timestamp units, data selection and quality counts.
- Build historical features using only information available before each target.
- Keep training and inference feature transformations consistent.
- Use simulated events for the streaming demonstration and label them as synthetic.
- Keep local development independent of AWS access. Document cloud costs and cleanup.

## Review Focus

- Invalid timestamps and duplicate reviews must produce predictable quality counts.
- Future interactions must never enter a training example's history.
- Unknown users, items and categories must follow documented fallback rules.
- Duplicate or late events must not corrupt user state or recommendations.
- A consumer must reject incomplete or mismatched model bundles.

## Task 1: Read and validate review data

**Files** `src/ingest.py`, `src/preprocess.py`, `tests/test_preprocess.py`, `tests/fixtures/reviews.jsonl`, `pyproject.toml`.

**Interface** `clean_reviews(path: str, timestamp_unit: str) -> tuple[DataFrame, dict]` returns valid rows and quality counts.

- [x] Create a three-row JSONL fixture and tests for missing IDs, invalid ratings, timestamps and duplicates.
- [x] Run `python -m pytest tests/test_preprocess.py -v` and confirm the expected failures.
- [x] Implement JSONL reading, validation, UTC conversion and quality counts.
- [x] Add a command to write Parquet and the quality report. Verify a Parquet round trip.
- [x] Run the local test suite and confirm it passes.

## Task 2: Prepare features and temporal splits

**Files** `src/features.py`, `src/metadata.py`, `tests/test_features.py`, `tests/fixtures/products.jsonl`.

**Interfaces** `split_by_time(reviews, validation_start, test_start) -> tuple[DataFrame, DataFrame, DataFrame]` and `build_examples(reviews, products, max_history: int) -> DataFrame`.

- [x] Write tests for cutoff boundaries, missing metadata and histories that exclude the target and future reviews.
- [x] Run `python -m pytest tests/test_features.py -v` and confirm the expected failures.
- [x] Join metadata by parent_asin and build positive next-item examples with bounded histories.
- [x] Fit ID and category mappings on training data and reserve unknown values.
- [x] Run the local suite and confirm all tests pass.

## Task 3: Add the baseline and evaluation

**Files** `src/popularity.py`, `src/evaluate.py`, `tests/test_popularity.py`, `tests/test_evaluate.py`.

**Interfaces** `fit_popularity(train: DataFrame) -> list[str]` returns ranked IDs. `evaluate(recommend, test, catalog, k: int) -> dict` reports retrieval metrics and eligible counts.

- [x] Write tests for smoothed rating order, deterministic ties, seen-item filtering and hand calculated Recall and NDCG.
- [x] Run the focused tests and confirm the expected failures.
- [x] Implement the baseline, catalog coverage and metric aggregation. Validate small NDCG cases against scikit-learn.
- [x] Run the local suite and confirm all tests pass.

## Task 4: Train the Two Tower model

**Files** `src/model.py`, `src/train.py`, `tests/test_model.py`, `tests/test_train.py`.

**Interfaces** `UserTower.forward(user_ids, history_ids, history_categories, mask) -> Tensor` and `ItemTower.forward(item_ids, categories) -> Tensor` produce vectors of equal dimension. `train_model(examples, config) -> ModelBundle` returns trained towers and mappings.

- [x] Write tests for output shapes, padding masks, unknown IDs and duplicate target masking in the contrastive loss.
- [x] Run `python -m pytest tests/test_model.py tests/test_train.py -v` and confirm the expected failures.
- [x] Implement embedding layers, pooling, projections and contrastive training with a fixed seed.
- [x] Test a small training run and verify finite loss and reproducible output.
- [x] Compare retrieval against the baseline on the same validation and test protocols. Record metrics and cold start exclusions.
- [x] Run the local suite and confirm all tests pass.

## Task 5: Publish and load model bundles

**Files** `src/artifacts.py`, `src/retrieval.py`, `tests/test_artifacts.py`, `tests/test_retrieval.py`.

**Interfaces** `save_bundle(bundle, path: str) -> None`, `load_bundle(path: str) -> ModelBundle` and `retrieve(bundle, user_state, k: int = 10) -> list[str]`.

- [x] Write tests for bundle round trips, mismatched versions, missing artifacts and filtering.
- [x] Run the focused tests and confirm the expected failures.
- [x] Save weights, mappings, item vectors, history, fallback ranking and a version manifest together.
- [x] Implement bounded catalog scoring and verify results match before and after loading.
- [x] Run the local suite and confirm all tests pass.

## Task 6: Replay local events

**Files** `src/events.py`, `src/consumer.py`, `src/state_store.py`, `tests/test_consumer.py`.

**Interfaces** `process_event(event, store, bundle) -> None` updates bounded user state and recommendations. `generate_events(seed: int, count: int) -> Iterator[dict]` produces deterministic events.

- [x] Write tests for malformed events, unknown items, duplicate IDs, late events and new users.
- [x] Run `python -m pytest tests/test_consumer.py -v` and confirm the expected failures.
- [x] Implement the producer, local store and consumer using the same feature encoder as training.
- [x] Verify repeated replay is idempotent and a new relevant event updates state.
- [x] Run the local suite and confirm all tests pass.

## Task 7: Serve current recommendations

**Files** `api/main.py`, `tests/test_api.py`, `Dockerfile`, `.dockerignore`.

**Interface** GET /recommendations/{user_id} returns user_id, recommendations, model_version and updated_at.

- [x] Write API tests for stored results, unknown users and missing active bundles.
- [x] Run `python -m pytest tests/test_api.py -v` and confirm the expected failures.
- [x] Implement FastAPI using the state store interface and popularity fallback.
- [x] Build the API container and verify it can read a local sample bundle.
- [x] Run the local suite and confirm all tests pass.

## Task 8: Add AWS batch processing

**Files** `aws/glue_job.py`, `aws/athena_queries.sql`, `tests/test_spark_preprocess.py`, `.doc/aws-runbook.md`.

**Interface** The Glue job accepts input and output S3 paths and an explicit timestamp unit.

- [ ] Write Spark parity tests against the local fixture and run them to confirm the missing transformation.
- [ ] Implement PySpark validation, deduplication and quality counts.
- [x] Verify matching output rows and counts in local Spark.
- [x] Add Athena queries and document S3 prefixes, catalog setup, Glue arguments and output locations.
- [x] Run a bounded AWS sample and record the result in .doc/cloud-validation.md. Cleanup remains pending.

## Task 9: Connect AWS streaming

**Files** `aws/stream_consumer.py`, `aws/dynamodb_store.py`, `aws/event_producer.py`, `tests/test_dynamodb_store.py`, `tests/test_stream_handler.py`.

**Interface** The Lambda handler decodes Kinesis records and calls process_event. The DynamoDB adapter implements the local state store contract.

- [ ] Write adapter tests for duplicate markers, revision conflicts and atomic state and result updates.
- [ ] Run the focused tests and confirm the expected failures.
- [ ] Implement the adapter with conditional transactions and bounded retries.
- [ ] Implement Kinesis event decoding and failure reporting. Package the matching model bundle for inference.
- [x] Document stream creation, event source mapping, table setup, replay and failure inspection.
- [x] Run a bounded AWS replay and verify stored results. See .doc/cloud-validation.md for limitations and pending cleanup.

## Task 10: Deliver reproducible workflows

**Files** `README.md`, `.gitignore`, `.github/workflows/ci.yml`, `.doc/evaluation.md`, `.doc/aws-runbook.md`.

- [x] Document sample acquisition, local ETL, training, bundle publication, event replay and API startup.
- [x] Add CI for local tests and document the optional Spark checks.
- [x] Document batch scheduling, bundle activation and rollback.
- [ ] Record cloud processing latency after the AWS demonstration. Local metrics and limitations are in .doc/evaluation.md.
- [x] Verify the documented local workflow from a clean environment. Record cloud validation separately.

## Completion

Review each task's changes before committing. Keep generated datasets and model artifacts outside Git. No cloud deployment is required for local tests.
