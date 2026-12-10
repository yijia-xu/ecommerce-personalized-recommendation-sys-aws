-- Run against the processed reviews table registered in the Glue Data Catalog.
SELECT parent_asin, COUNT(*) AS review_count, AVG(rating) AS avg_rating
FROM reviews
GROUP BY parent_asin
ORDER BY review_count DESC, parent_asin
LIMIT 20;

SELECT COUNT(*) AS rows,
       COUNT(DISTINCT user_id) AS users,
       COUNT(DISTINCT parent_asin) AS products,
       MIN(timestamp) AS first_review,
       MAX(timestamp) AS last_review
FROM reviews;

SELECT COUNT(*) AS invalid_rows
FROM reviews
WHERE user_id IS NULL OR parent_asin IS NULL OR rating NOT BETWEEN 1 AND 5
   OR timestamp IS NULL;
