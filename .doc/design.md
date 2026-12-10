# E-commerce Recommendation Platform Design

## 1. Overview

Build a portfolio project with balanced data engineering and machine learning work. A batch pipeline prepares historical data and trains a Two Tower retrieval model. A streaming pipeline consumes simulated shopping events and uses the trained model to refresh recommendations for each user.

## 2. Goals and Scope

### Goals

- Process Amazon Reviews 2023 Electronics reviews and product metadata in a reproducible local workflow.
- Train a popularity baseline and a PyTorch Two Tower model. Evaluate retrieval quality on a chronological holdout.
- Generate simulated view and add_to_cart events, consume them locally and on AWS, and update user state and recommendations.
- Use S3, Glue/PySpark and Athena for batch data processing. Demonstrate Kinesis, Lambda and DynamoDB for streaming.
- Expose the latest recommendations through FastAPI. Include Docker, automated tests, CI and operating instructions.

### Non-Goals

Real shopping event logs, purchase prediction, online model training and a separate ranking model are outside version 1. ALS and Hugging Face text embeddings are optional future comparisons.

## 3. System Architecture

~~~text
Historical reviews + product metadata
                  |
             Batch pipeline
                  |
       Versioned model bundle
                  |
                  v
Simulated events -> Streaming pipeline
                          |
                  Latest recommendations
                          |
                       FastAPI
~~~

The batch pipeline produces the model bundle and item vectors. The streaming pipeline uses the active bundle to score products as user history changes.

### 3.1 Batch Pipeline

~~~text
Amazon Reviews + Product Metadata
                |
             S3 raw
                |
        Glue / PySpark ETL
                |
       S3 processed Parquet ---- Athena
                |
     Time split + feature preparation
                |
       Training / validation / test
                |
   Popularity baseline + Two Tower training
                |
      Evaluation + versioned artifacts
                |
               S3
~~~

### 3.2 Streaming Pipeline

~~~text
Simulated Event Producer
          |
     Kinesis Stream
          |
        Lambda
          |
   Validate + update user history
          |
   User Tower + versioned item vectors
          |
   Score eligible items and select Top 10
          |
   DynamoDB user state + recommendations
          |
       FastAPI
~~~

## 4. Data Sources and Contracts

### 4.1 Historical Reviews and Product Metadata

Amazon Reviews 2023 supplies review records with user_id, parent_asin, rating and timestamp. Product metadata supplies parent_asin, title and category information where available. Join on parent_asin and use an unknown category for missing metadata. Confirm the source timestamp unit before converting to UTC.

Reviews indicate expressed preferences. They do not provide a complete stream of views or cart events.

### 4.2 Simulated Events

A deterministic event producer simulates website activity using a documented seed and a catalog of known products. It emits event_id, user_id, item_id, event_type and UTC event_time. The item_id corresponds to parent_asin. Synthetic events demonstrate processing and inference behavior.

### 4.3 Data Quality

Preserve raw input. Count invalid records and exact duplicates. Retain valid IDs, ratings in 1–5 and parseable timestamps. Deduplicate identical reviews; resolve repeated user and product pairs within each time partition by latest timestamp and a deterministic tie rule. Record input selection, row counts and time ranges.

## 5. Batch Processing and Feature Preparation

Develop ETL locally with pandas and PyArrow. Port validation to PySpark and check parity on the same fixture. Store raw, processed, features and models under separate S3 prefixes. Athena queries review counts, average ratings and quality summaries. Training can run locally on a bounded sample in version 1.

Use a fixed chronological train, validation and test split. Build each training example from a positive review (rating 4 or 5) and only the user's earlier positive reviews. Limit history to a configured length. Holdout labels and future interactions must not enter historical features. Use validation for tuning and reserve the test period for final evaluation. Current metadata may reflect a later snapshot, so document this limitation.

## 6. Machine Learning Design

### 6.1 Two Tower Model

The User Tower combines a learned user ID embedding with a pooled embedding of recent product IDs and their categories. Use an unknown ID representation for new users and train with some user IDs masked to exercise this path. The Item Tower combines product ID and category embeddings through a small neural network. Project both outputs to the same configured dimension and score by dot product.

Train on positive next-item examples with a contrastive retrieval loss using in-batch negatives. Mask duplicate target items and known prior positives when constructing negatives. Treat unobserved items as imperfect negatives. Keep the first model small enough for CPU inference on the demo catalog.

### 6.2 Baseline and Evaluation

The popularity baseline ranks items by a rating mean smoothed toward the training mean with a minimum review count. Use deterministic ties. Compare both methods on the same eligible training catalog and chronological test users with Recall@10, NDCG@10 and catalog coverage. Report exclusions and cold start counts. Use scikit-learn NDCG on small reference cases to validate the ranking metric implementation.

### 6.3 Model Artifacts

Publish a versioned bundle containing User Tower weights, ID and category mappings, feature configuration, item vectors, catalog IDs, popularity ranking and training history for filtering. Record the data cutoff and model version. Generate item vectors in the batch job. Load the User Tower and item vectors from the same version. Activate a bundle only when all artifacts are available.

## 7. Streaming Processing

The producer emits view and add_to_cart events. Partition by user ID. The consumer validates events and maintains bounded recent history ordered by event time. The first model uses item history for both event types, matching the feature format used during training. Event types remain available for future experiments. Seed existing users with training history; use recent events for new users. Unknown items are counted and skipped.

Use event_id for deduplication within a documented retention window. Keep event time and a state revision. Late events enter the bounded history if relevant; events outside the retained history do not change the ranking. Update state, processed event marker and recommendation result atomically with a revision check. Retry conflicts and record failures for inspection. Lambda can receive duplicate records from Kinesis, so processing must be idempotent within the retention window.

Use the active model version to encode the updated user state. Score the bounded demo catalog against precomputed item vectors. Filter previously reviewed and recently observed items, deduplicate results and return up to 10 IDs. With no usable history, return the popularity fallback. Record event processing latency and model version. Keep simulated stream evaluation separate from offline model quality claims.

## 8. Serving and Operations

FastAPI exposes GET /recommendations/{user_id}. Return the latest ordered product IDs, model_version and updated_at. If no state exists, return the active popularity fallback. Use a local state adapter for development and DynamoDB for the AWS demonstration. Run the consumer with the model bundle packaged for the demo environment and measure cold start and inference latency.

Document local replay, batch retraining, bundle publication and activation, rollback to a previous bundle, AWS deployment and cleanup. Monitor invalid events, duplicate events, processing failures and lag. Record cloud costs and remove demo resources after the run.

## 9. Acceptance Criteria

- A local command reproduces cleaned data, training artifacts and offline metrics from a fixed sample.
- The two models are evaluated on the same time split and candidate rules.
- Replaying the same event does not double count it. A relevant new event updates user state and can change the recommendation.
- The API returns unique eligible products and identifies the model version. New users receive a fallback when no usable history exists.
- Local and Glue cleaning agree on a shared fixture. An AWS demonstration covers S3, Glue, Athena, Kinesis, Lambda and DynamoDB when cloud access is available.
- CI runs local tests. The README and runbook document setup, limitations, scheduling and cleanup.

## 10. References

- [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)
- [AWS recommendation sample](https://github.com/aws-samples/sagemaker-feature-store-real-time-recommendations)
- [Kinesis and Lambda integration](https://docs.aws.amazon.com/lambda/latest/dg/with-kinesis.html)
- [Two Tower retrieval tutorial](https://www.tensorflow.org/recommenders/examples/basic_retrieval)
- [scikit-learn NDCG](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html)
