# E-commerce Recommendation Platform

A portfolio project connecting batch data preparation and Two Tower training to a streaming recommendation consumer. The local demo uses synthetic reviews and shopping events. Amazon Reviews 2023 can supply historical reviews and product metadata for a separate experiment.

## Architecture

The batch pipeline validates reviews, prepares chronological splits, trains a popularity baseline and a PyTorch Two Tower retrieval model, and exports a versioned bundle. The streaming consumer updates user history and scores the catalog using the bundle. FastAPI reads the latest results.

AWS batch processing uses S3, Glue/PySpark and Athena. AWS streaming uses Kinesis, Lambda and DynamoDB. See .doc/aws-runbook.md for the cloud demonstration and .doc/cloud-validation.md for observed results and remaining validation.

## Local quickstart

Use Python 3.11 or later. Create a virtual environment and install the project.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
~~~

Generate synthetic review and product files, then train and evaluate.

~~~bash
python -m recsys.demo --output work/demo
python -m recsys.pipeline \
  --reviews work/demo/reviews.jsonl \
  --products work/demo/products.jsonl \
  --timestamp-unit ms \
  --validation-start 2020-02-01 \
  --test-start 2020-03-01 \
  --output work/run
~~~

The output contains clean and split Parquet files, bundle.pt and evaluation.json. The demo verifies the workflow and does not establish real recommendation quality.

Replay events and start the API in the same environment.

~~~bash
python -m recsys.replay --bundle work/run/bundle.pt --state-db work/state.db --seed 42 --count 20
RECSYS_BUNDLE=work/run/bundle.pt RECSYS_STATE_DB=work/state.db uvicorn recsys.api:app --port 8000
~~~

Open http://localhost:8000/recommendations/U000 or the interactive API at http://localhost:8000/docs. Repeating the same replay against the same state database produces duplicate outcomes within the retention window.

## Real data experiment

Download the Electronics reviews and metadata from the [dataset site](https://amazon-reviews-2023.github.io/). The reader accepts JSONL and gzip files. Choose a bounded, reproducible sample and record its selection and time range. Confirm the timestamp unit in the source before running the pipeline. Set the two cutoff dates to periods within that sample.

Reviews express preferences. The event producer simulates views and cart additions, so streaming replay measures pipeline behavior. Evaluate retrieval quality using the chronological review holdout and report cold start exclusions.

## Reproduce the Electronics experiment

The sampler reads bounded prefixes using curl and selects active users among frequently reviewed products. It records selection details and cutoff dates in sample.json. This selection is biased toward popular items and active users.

~~~bash
python -m recsys.sample --output work/amazon-dense --review-limit 100000 \
  --top-items 1000 --metadata-limit 200000 --max-users 500 --seed 42
python -m recsys.pipeline --reviews work/amazon-dense/reviews.jsonl \
  --products work/amazon-dense/products.jsonl --timestamp-unit ms \
  --validation-start 2019-12-25T00:53:45.987000+00:00 \
  --test-start 2021-03-06T13:39:32.060000+00:00 \
  --model-version amazon-v1 --output work/amazon-dense-run
~~~

If source contents change, use the dates in the generated sample.json. See .doc/evaluation.md for the measured results and limitations.

## Model and evaluation

The User Tower combines a user embedding with pooled recent item and category embeddings. The Item Tower encodes product IDs and categories. Retrieval scores are vector dot products. The demo scores the bounded catalog directly. The popularity baseline uses smoothed mean ratings.

The evaluation compares Recall@10, NDCG@10 and catalog coverage using a fixed training snapshot. Unknown users without usable history receive popularity results. Model bundles contain the matching encoder, item vectors, mappings and training history.

## Optional Spark checks

Install Java and the Spark extra, then run the parity test.

~~~bash
python -m pip install -e ".[dev,spark]"
python -m pytest tests/test_spark.py -q
~~~

The Spark job checks JSON field types before transforming records. This adds Python worker overhead. Spark timestamps support seconds, milliseconds and microseconds in this project.

## Docker

Build the API image and mount the local output directory.

~~~bash
docker build -t ecommerce-recommendations .
docker run --rm -p 8000:8000 -v "$PWD/work:/app/work" \
  -e RECSYS_BUNDLE=/app/work/run/bundle.pt \
  -e RECSYS_STATE_DB=/app/work/state.db ecommerce-recommendations
~~~

## Project layout

- src/recsys contains ingestion, features, training, retrieval, event processing and serving.
- aws contains the Glue entry point, Athena queries, event producer and Lambda image definition.
- tests contains local and integration checks.
- .doc contains the design, implementation plan and AWS runbook.

Generated files belong in work/ and are excluded from Git. AWS execution requires an account and may incur charges. Follow the runbook for the demonstration and cleanup.

## Lightweight Lambda deployment

Training remains in PyTorch. Export the trained user tower and precomputed item
vectors to JSON for a standard-library inference runtime. The Lambda ZIP contains
the stream handler and its project modules. It does not include PyTorch, pandas,
or NumPy. AWS Lambda supplies boto3.

~~~bash
python -m recsys.portable_export work/amazon-dense-run/bundle.pt \
  work/amazon-dense-run/bundle.portable.json
python -m recsys.portable_verify work/amazon-dense-run/bundle.pt \
  work/amazon-dense-run/bundle.portable.json \
  --report work/amazon-dense-run/portable-parity.json
python -m recsys.package_lambda work/lambda/recsys-lambda.zip
~~~

Use the ZIP with the Python 3.12 Lambda runtime and handler
`recsys.aws_stream.handler`. Upload the exported JSON to a versioned S3 object
and set `RECSYS_BUNDLE_S3_URI` to that object's URI. Set
`RECSYS_DYNAMODB_TABLE` to the state table name. The JSON and ZIP are separate
artifacts. The original `bundle.pt` remains available for training and evaluation.

The parity command compares scores and ordered Top 10 results for all training
users. It exits with a nonzero status when the score error exceeds 1e-5 or any
Top 10 ordering differs. Floating-point results can vary near score ties.
