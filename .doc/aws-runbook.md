# AWS Demonstration Runbook

## Prerequisites

An AWS account with access to S3, Glue, Athena, Kinesis, Lambda, DynamoDB is needed for the cloud demonstration. Use a single region. Choose a small sample and review service costs before starting. The batch demonstration was validated in us-east-2. Validate streaming in your account before relying on it.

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

1. Export the trained model and build the Lambda ZIP using the commands in the README.
2. Upload the portable JSON to a versioned S3 path. Create a DynamoDB table with
   a string partition key named `pk` and a Python 3.12 Lambda function using
   `work/lambda/recsys-lambda.zip` and handler `recsys.aws_stream.handler`.
3. Set `RECSYS_BUNDLE_S3_URI` to the portable JSON URI and
   `RECSYS_DYNAMODB_TABLE` to the table name.
4. Create a Kinesis stream, connect it to the function and enable partial batch
   failure reporting. Use a small batch size for the demonstration.
5. Send synthetic events from the local environment.

~~~bash
python aws/event_producer.py --stream STREAM_NAME --bundle work/amazon-dense-run/bundle.pt --seed 42 --count 20
~~~

6. Start the API with the same portable JSON and `RECSYS_DYNAMODB_TABLE` set.
   Query a user from the event sample and check the model version and state.
   Replaying the same event IDs within the retention window should not change state.
7. Record results and failures. The event producer simulates behavior and does
   not measure real shopping conversion.

## Operations

Use a new immutable bundle path for each model version. Activate the matching bundle in both the consumer and API. Existing user results retain their recorded version until the next event updates them. To roll back, select the previous bundle and replay a controlled sample.

The Lambda handler reports failed sequence numbers for retry. Inspect repeated failures and the stream lag before replaying. Local and DynamoDB event markers retain deduplication information for 24 hours by default.

After the demonstration, remove the event mapping, function, stream, table, Glue job and catalog entries, Athena results, and demonstration S3 objects and bucket. Check the account for remaining resources and costs.

## Scheduling batch runs

Run Glue against a new output prefix for each scheduled batch. A Glue trigger can start the ETL job on a schedule. After successful ETL, run the local training command or scripts/run_batch.sh on a machine with the bounded input files. Publish a new version only after reviewing validation metrics. Keep the previous bundle available for rollback.

For local scheduled runs, invoke the batch script from the repository root with the project Python environment active. Supply a unique output directory and model version for each run. The script takes review and product paths, timestamp unit, validation and test cutoffs, output directory and version in that order.

The portable runtime uses Python floating-point arithmetic. Near-tied scores may
rank differently from PyTorch, so run the parity check for each model version.
