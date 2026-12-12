"""
Part B engine reconciliation.

SQLite ROUND uses half-away-from-zero; pandas uses ties-to-even.
Therefore, exact half-way values can differ by 0.01. The comparison
allows 0.01 + 1e-9 to account for this floating-point difference.
"""

import os
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


DB_PATH = "data/care.db"
QUERY_PATH = "queries.sql"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_named_queries(path):
    text = open(path, encoding="utf-8").read()
    matches = re.findall(
        r"-- name:\s*(\w+)\s*\n(.*?)(?=-- name:|\Z)",
        text,
        flags=re.S,
    )
    return {name: sql.strip() for name, sql in matches}


def timed(function):
    start = time.perf_counter()
    result = function()
    seconds = time.perf_counter() - start
    return result, seconds


def compare_frames(sql_df, other_df):
    if list(sql_df.columns) != list(other_df.columns):
        return False

    if len(sql_df) != len(other_df):
        return False

    left = sql_df.reset_index(drop=True)
    right = other_df.reset_index(drop=True)

    for column in left.columns:
        a = left[column]
        b = right[column]

        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
            bv = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)

            if not np.allclose(
                av, bv, atol=0.01 + 1e-9, rtol=0, equal_nan=True
            ):
                return False
        else:
            av = a.fillna("<NULL>").astype(str).to_numpy()
            bv = b.fillna("<NULL>").astype(str).to_numpy()

            if not np.array_equal(av, bv):
                return False

    return True


def pandas_q02(plans, subscribers):
    joined = plans.merge(subscribers, on="plan_id", how="inner")

    result = (
        joined.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churned_count=("churned", "sum"),
        )
    )

    result["churn_rate_pct"] = (
        100.0 * result["churned_count"] / result["subscribers"]
    )

    return (
        result[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]
        .sort_values("plan_id")
        .reset_index(drop=True)
    )


def pandas_q03(plans, subscribers):
    joined = plans[["plan_id", "plan_name"]].merge(
        subscribers[["plan_id", "subscriber_id"]],
        on="plan_id",
        how="left",
    )

    result = (
        joined.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
        .reset_index(drop=True)
    )

    return result


def pandas_q05(tickets):
    billing = set(
        tickets.loc[
            tickets["category"] == "billing", "subscriber_id"
        ].dropna()
    )

    router = set(
        tickets.loc[
            tickets["category"] == "router", "subscriber_id"
        ].dropna()
    )

    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subscribers):
    data = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    data["row_num"] = (
        data.groupby("city")["monthly_charges_inr"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    data["rnk"] = (
        data.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    data["dense_rnk"] = (
        data.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )

    data["city_avg_charges_inr"] = (
        data.groupby("city")["monthly_charges_inr"].transform("mean")
    )

    result = data[data["row_num"] <= 3].copy()

    return (
        result[
            [
                "city",
                "subscriber_id",
                "monthly_charges_inr",
                "row_num",
                "rnk",
                "dense_rnk",
                "city_avg_charges_inr",
            ]
        ]
        .sort_values(["city", "row_num"])
        .reset_index(drop=True)
    )


def pandas_q08(monthly_usage):
    data = monthly_usage.copy()

    data["month_sort"] = pd.to_datetime(data["month"], errors="coerce")

    if data["month_sort"].isna().any():
        raise ValueError("Could not parse one or more month values in monthly_usage.csv")

    data = data.sort_values(
        ["subscriber_id", "month_sort"]
    ).reset_index(drop=True)

    grouped = data.groupby("subscriber_id", sort=False)

    data["usage_sep_gb"] = grouped["data_gb"].shift(1)
    data["usage_change_pct"] = (
        (data["data_gb"] - data["usage_sep_gb"])
        / data["usage_sep_gb"]
        * 100
    )

    data["usage_3m_avg_gb"] = (
        data.groupby("subscriber_id")["data_gb"]
        .transform(lambda values: values.rolling(3, min_periods=1).mean())
    )

    october = data[
        data["month_sort"].dt.month == 10
    ].copy()

    result = october.rename(
        columns={"data_gb": "usage_oct_gb"}
    )[
        [
            "subscriber_id",
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb",
        ]
    ]

    result["usage_change_pct"] = result["usage_change_pct"].round(2)
    result["usage_3m_avg_gb"] = result["usage_3m_avg_gb"].round(2)

    return result.sort_values("subscriber_id").reset_index(drop=True)


def duckdb_q07(subscribers):
    con = duckdb.connect()
    con.register("subscribers_df", subscribers)

    result = con.execute("""
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id
            ) AS row_num,
            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ) AS city_avg_charges_inr
        FROM subscribers_df
        QUALIFY row_num <= 3
        ORDER BY city, row_num
    """).df()

    con.close()
    return result


def main():
    queries = load_named_queries(QUERY_PATH)

    required = [
        "q01_filter",
        "q02_plan_summary",
        "q03_plan_leftjoin",
        "q05_set_operations",
        "q07_top_per_city",
        "q08_usage_trend",
    ]

    missing = [name for name in required if name not in queries]
    if missing:
        raise ValueError(f"Missing named queries: {missing}")

    con = sqlite3.connect(DB_PATH)

    plans = pd.read_csv("data/plans.csv")
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    monthly_usage = pd.read_csv("data/clean/monthly_usage.csv")

    # Use the same database tables and named SQL queries for reference results.
    sql_results = {}
    sqlite_times = {}

    for name in [
        "q02_plan_summary",
        "q03_plan_leftjoin",
        "q05_set_operations",
        "q07_top_per_city",
        "q08_usage_trend",
    ]:
        if name in ["q07_top_per_city", "q08_usage_trend"]:
            sql_results[name], sqlite_times[name] = timed(
                lambda n=name: pd.read_sql_query(queries[n], con)
            )
        else:
            sql_results[name] = pd.read_sql_query(queries[name], con)

    # Recompute the five required queries in pandas.
    pandas_results = {}

    pandas_results["q02_plan_summary"], pandas_times_q02 = timed(
        lambda: pandas_q02(plans, subscribers)
    )
    pandas_results["q03_plan_leftjoin"] = pandas_q03(plans, subscribers)
    pandas_results["q05_set_operations"] = pandas_q05(tickets)

    pandas_results["q07_top_per_city"], pandas_times_q07 = timed(
        lambda: pandas_q07(subscribers)
    )
    pandas_results["q08_usage_trend"], pandas_times_q08 = timed(
        lambda: pandas_q08(monthly_usage)
    )

    # Recompute q07 with DuckDB.
    duckdb_results = {}
    duckdb_results["q07_top_per_city"], duckdb_times_q07 = timed(
        lambda: duckdb_q07(subscribers)
    )

    # Also time q08 in DuckDB for the engine comparison.
    def duckdb_q08(data):
        db = duckdb.connect()
        db.register("usage_df", data)

        result = db.execute("""
            WITH usage_window AS (
                SELECT
                    subscriber_id,
                    month,
                    data_gb,
                    LAG(data_gb) OVER (
                        PARTITION BY subscriber_id ORDER BY month
                    ) AS usage_sep_gb,
                    AVG(data_gb) OVER (
                        PARTITION BY subscriber_id
                        ORDER BY month
                        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                    ) AS usage_3m_avg_gb
                FROM usage_df
            )
            SELECT
                subscriber_id,
                data_gb AS usage_oct_gb,
                usage_sep_gb,
                ROUND(
                    100.0 * (data_gb - usage_sep_gb) / usage_sep_gb, 2
                ) AS usage_change_pct,
                ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
            FROM usage_window
            WHERE CAST(SUBSTRING(month, 6, 2) AS INTEGER) = 10
            ORDER BY subscriber_id
        """).df()

        db.close()
        return result

    _, duckdb_times_q08 = timed(lambda: duckdb_q08(monthly_usage))

    # Compare the SQL and independently recomputed results.
    reconciliation_rows = []

    for name, other in pandas_results.items():
        reconciliation_rows.append({
            "query": name,
            "engine": "pandas",
            "rows_sql": len(sql_results[name]),
            "rows_other": len(other),
            "match": compare_frames(sql_results[name], other),
        })

    reconciliation_rows.append({
        "query": "q07_top_per_city",
        "engine": "duckdb",
        "rows_sql": len(sql_results["q07_top_per_city"]),
        "rows_other": len(duckdb_results["q07_top_per_city"]),
        "match": compare_frames(
            sql_results["q07_top_per_city"],
            duckdb_results["q07_top_per_city"],
        ),
    })

    reconciliation = pd.DataFrame(
        reconciliation_rows,
        columns=["query", "engine", "rows_sql", "rows_other", "match"],
    )

    reconciliation.to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False
    )

    # q01 without LIMIT/OFFSET.
    q01_unpaged = re.sub(
        r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*;?\s*$",
        "",
        queries["q01_filter"],
        flags=re.I,
    )

    q01_count = len(pd.read_sql_query(q01_unpaged, con))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as file:
        file.write(f"{q01_count}\n")

    con.close()

    # Timing comparison: q07 and q08 in all three engines.
    engine_rows = [
        {"engine": "SQLite", "query": "q07", "seconds": sqlite_times["q07_top_per_city"]},
        {"engine": "SQLite", "query": "q08", "seconds": sqlite_times["q08_usage_trend"]},
        {"engine": "pandas", "query": "q07", "seconds": pandas_times_q07},
        {"engine": "pandas", "query": "q08", "seconds": pandas_times_q08},
        {"engine": "DuckDB", "query": "q07", "seconds": duckdb_times_q07},
        {"engine": "DuckDB", "query": "q08", "seconds": duckdb_times_q08},
    ]

    pd.DataFrame(
        engine_rows, columns=["engine", "query", "seconds"]
    ).to_csv("outputs/engine_comparison.csv", index=False)

    print("\nReconciliation results:")
    print(reconciliation.to_string(index=False))

    print(f"\nq01 unpaged rows: {q01_count}")
    print("\nEngine comparison:")
    print(pd.DataFrame(engine_rows).to_string(index=False))

    if not reconciliation["match"].all():
        raise AssertionError(
            "One or more reconciliation checks failed. "
            "Check outputs/sql_pandas_reconciliation.csv"
        )

    if q01_count != 31:
        raise AssertionError(f"Expected q01 unpaged count 31, got {q01_count}")

    print("\nPart B reconciliation completed successfully.")


if __name__ == "__main__":
    main()
