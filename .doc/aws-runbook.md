# AWS Demonstration Runbook

## Prerequisites

An AWS account with access to S3, Glue, Athena, Kinesis, Lambda, DynamoDB and a container image registry is needed for the cloud demonstration. Use a single region. Choose a small sample and review service costs before starting. Cloud execution has not yet been validated in AWS.

## Batch processing

1. Create a demonstration S3 bucket and upload the sample reviews under a raw/ prefix. Keep the original file unchanged.
2. Package the Python source for Glue. From the repository root, create work/ and run the following command.

~~~bash
mkdir -p work
(cd src && python -m zipfile -c ../work/recsys.zip recsys)
~~~

3. Upload aws/glue_job.py and work/recsys.zip to the bucket. Create a Glue Spark job using a compatible Spark runtime and the script. Supply the ZIP through the extra Python files setting.
4. Run the job with input, output, report and timestamp-unit arguments. Use fresh output prefixes for each run because the job refuses to overwrite existing output.

~~~text
--input s3://BUCKET/raw/reviews.jsonl
--output s3://BUCKET/processed/RUN_ID/
--report s3://BUCKET/quality/RUN_ID/
--timestamp-unit ms
~~~

5. Register the processed Parquet prefix as a Glue Data Catalog table named reviews. Set the Athena query result location and run aws/athena_queries.sql. Compare counts with the quality report.
6. Download the bounded processed data or use the original sample for local training. Publish the resulting bundle.pt to an immutable versioned S3 object path such as models/v1/bundle.pt. Record the data cutoff and model version.

## Streaming demonstration

1. Create a Kinesis data stream and a DynamoDB table with a string partition key named pk. The state adapter uses expires as the marker expiration attribute. Configure table expiration for that attribute if desired.
2. Build the Lambda container image from the repository root using aws/Dockerfile.lambda. Publish it to the account's container registry and create a Lambda function for the matching architecture.
3. Set RECSYS_BUNDLE_S3_URI to the versioned bundle object and RECSYS_DYNAMODB_TABLE to the table name. Connect the stream to the function and enable partial batch failure reporting. Use a small batch size for the demonstration.
4. Send synthetic events from the local environment.

~~~bash
python aws/event_producer.py --stream STREAM_NAME --bundle work/run/bundle.pt --seed 42 --count 20
~~~

5. Start the API with the same bundle and RECSYS_DYNAMODB_TABLE set. Query a user from the event sample. Check the model version, event outcomes, processing lag and recommendation changes. Replaying the same event IDs within the retention window should not change state.
6. Record results and any failures. The event producer uses simulated behavior. Its results do not measure real shopping conversion.

## Operations

Use a new immutable bundle path for each model version. Activate the matching bundle in both the consumer and API. Existing user results retain their recorded version until the next event updates them. To roll back, select the previous bundle and replay a controlled sample.

The Lambda handler reports failed sequence numbers for retry. Inspect repeated failures and the stream lag before replaying. Local and DynamoDB event markers retain deduplication information for 24 hours by default.

After the demonstration, remove the event mapping, function, stream, table, container image, Glue job and catalog entries, Athena results, and demonstration S3 objects and bucket. Check the account for remaining resources and costs.

## Scheduling batch runs

Run Glue against a new output prefix for each scheduled batch. A Glue trigger can start the ETL job on a schedule. After successful ETL, run the local training command or scripts/run_batch.sh on a machine with the bounded input files. Publish a new version only after reviewing validation metrics. Keep the previous bundle available for rollback.

For local scheduled runs, invoke the batch script from the repository root with the project Python environment active. Supply a unique output directory and model version for each run. The script takes review and product paths, timestamp unit, validation and test cutoffs, output directory and version in that order.

## Lightweight ZIP alternative

The container-based streaming steps above require ECR. To avoid ECR, use the
lightweight Lambda ZIP described in the README.

1. Export `bundle.pt` to `bundle.portable.json` with
   `python -m recsys.portable_export`.
2. Run `python -m recsys.portable_verify` against the original bundle and review
   the score error and Top 10 agreement.
3. Build `work/lambda/recsys-lambda.zip` with
   `python -m recsys.package_lambda work/lambda/recsys-lambda.zip`.
4. Store the portable JSON at a new versioned S3 path. Use the ZIP with Python
   3.12 and the handler `recsys.aws_stream.handler`.
5. Set `RECSYS_BUNDLE_S3_URI` to the portable JSON URI and
   `RECSYS_DYNAMODB_TABLE` to the state table name.
6. Continue with the Kinesis demonstration and check event outcomes and state.

The portable runtime uses Python floating-point arithmetic. Near-tied scores may
rank differently from PyTorch, so run the parity check for each model version.
