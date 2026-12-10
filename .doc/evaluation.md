# Local Evaluation Report

## Data

The Electronics sample was generated with seed 42. The first 100,000 source reviews were used to identify the 1,000 most reviewed products. Up to 500 users with at least three positive product interactions in that subset were sampled.

The sample contains 2,847 review rows, 500 users and 869 products. Metadata was found for 377 products after scanning 200,000 metadata records. Missing categories use the unknown value.

The cleaning stage removed 3 duplicates and rejected 0 rows. The resulting dataset contains 2,844 rows.

## Evaluation

Model version amazon-v1 used validation start 2019-12-25T00:53:45.987000+00:00 and test start 2021-03-06T13:39:32.060000+00:00. The training snapshot was used for both models. The test set had 102 eligible users and 90 excluded users. It contained 18 users absent from training.

| Model | Recall@10 | NDCG@10 | Catalog coverage |
| --- | --- | --- | --- |
| Popularity | 0.0882 | 0.0357 | 0.0161 |
| Two Tower | 0.0474 | 0.0182 | 0.5425 |

The popularity baseline performed better on test recall and NDCG in this run. Two Tower covered more of the training catalog. These results do not establish that the model improves recommendation quality.

## Limitations

The prefix and popularity selection favors active users and frequently reviewed products. Selection uses the full sampled period and can introduce selection bias. Metadata coverage is incomplete and metadata may reflect a later snapshot. The small sample is for pipeline validation. Streaming events are simulated and do not measure real conversion.

## Reproduction

Use the sample and pipeline commands in the README. The run configuration and full metrics are written to evaluation.json. The sample manifest records the source URLs, seed, limits and cutoff dates.
