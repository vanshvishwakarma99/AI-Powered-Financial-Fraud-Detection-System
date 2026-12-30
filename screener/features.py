"""Per-customer history features, computed in SQL from earlier rows only."""
import sqlite3

import pandas as pd

NUMERIC = ["amount", "hour", "is_foreign", "new_device",
           "prior_txns", "amount_ratio", "txns_24h"]
FEATURES = NUMERIC + ["category"]

QUERY = """
-- Each window looks only at EARLIER rows, so no future information leaks in.
SELECT
    txn_id, customer_id, ts, amount, category, is_foreign, new_device, is_fraud,
    CAST(strftime('%H', ts) AS INTEGER) AS hour,
    COUNT(*) OVER prior AS prior_txns,
    COALESCE(amount / AVG(amount) OVER prior, 1.0) AS amount_ratio,
    COUNT(*) OVER (
        PARTITION BY customer_id
        ORDER BY CAST(strftime('%s', ts) AS INTEGER)
        RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
    ) AS txns_24h
FROM transactions
WINDOW prior AS (
    PARTITION BY customer_id ORDER BY ts, txn_id
    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
)
ORDER BY ts, txn_id;
"""


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    with sqlite3.connect(":memory:") as con:
        raw.to_sql("transactions", con, index=False)
        return pd.read_sql_query(QUERY, con)
