-- SQLite. Amounts are delivered merchandise value (BRL cents), by purchase month.
CREATE VIEW sales AS
SELECT substr(o.order_purchase_timestamp, 1, 7) AS month,
       COALESCE(NULLIF(t.product_category_name_english, ''),
                NULLIF(p.product_category_name, ''), 'Uncategorized') AS category,
       i.order_id,
       CAST(ROUND(CAST(i.price AS REAL) * 100) AS INTEGER) AS cents
FROM items AS i
JOIN orders AS o ON o.order_id = i.order_id
LEFT JOIN products AS p ON p.product_id = i.product_id
LEFT JOIN translations AS t ON t.product_category_name = p.product_category_name
WHERE o.order_status = 'delivered'
  AND o.order_purchase_timestamp >= '2017-01-01'
  AND o.order_purchase_timestamp < '2018-09-01';

CREATE VIEW monthly AS
SELECT month, SUM(cents) AS sales_cents, COUNT(DISTINCT order_id) AS orders,
       COUNT(*) AS items
FROM sales GROUP BY month;

CREATE VIEW monthly_category AS
SELECT month, category, SUM(cents) AS sales_cents, COUNT(*) AS items
FROM sales GROUP BY month, category;

CREATE VIEW category_mom AS
WITH comparison AS (
  SELECT category,
         SUM(CASE WHEN month = '2018-07' THEN sales_cents ELSE 0 END) AS july_cents,
         SUM(CASE WHEN month = '2018-08' THEN sales_cents ELSE 0 END) AS august_cents
  FROM monthly_category
  WHERE month IN ('2018-07', '2018-08')
  GROUP BY category
)
SELECT category, july_cents, august_cents, august_cents - july_cents AS delta_cents
FROM comparison;
