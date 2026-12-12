
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all


os.makedirs("outputs", exist_ok=True)
os.makedirs("data/clean", exist_ok=True)

MISSING = {"", "NA", "null", "None"}

OUTPUT_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d",
    "autopay", "signup_date", "cancellation_reason",
    "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch",
    "signup_date_invalid",
]


def read_raw():
    return pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False,
    )


def is_missing(value):
    return str(value).strip() in MISSING


def write_audit(raw, plans):
    data = raw.copy()

    for col in data.columns:
        data[col] = data[col].astype(str).str.strip()

    exact_duplicates = int(data.duplicated().sum())
    after_exact = data.drop_duplicates()
    key_duplicates = int(after_exact.duplicated("subscriber_id").sum())

    tenure = pd.to_numeric(data["tenure_months"], errors="coerce")
    charges = pd.to_numeric(data["monthly_charges_inr"], errors="coerce")
    billed = pd.to_numeric(data["total_billed_inr"], errors="coerce")

    missing = lambda col: data[col].map(is_missing)

    valid_billing = (
        tenure.notna()
        & charges.notna()
        & (charges > 0)
        & billed.notna()
    )

    values = [
        ("rows", len(data)),
        ("exact_duplicate_rows", exact_duplicates),
        ("key_duplicate_rows_after_exact", key_duplicates),
        ("missing_tenure_months", int(missing("tenure_months").sum())),
        ("missing_monthly_charges_inr", int(missing("monthly_charges_inr").sum())),
        ("missing_support_calls_30d", int(missing("support_calls_30d").sum())),
        ("missing_plan_id", int(missing("plan_id").sum())),
        ("contract_distinct_raw", data.loc[~missing("contract"), "contract"].nunique()),
        ("city_distinct_raw", data.loc[~missing("city"), "city"].nunique()),
        ("tenure_out_of_range", int(((tenure < 1) | (tenure > 72)).sum())),
        ("monthly_charges_not_positive", int((charges <= 0).sum())),
        (
            "billing_total_mismatch",
            int((valid_billing & ((billed - tenure * charges).abs() > 0.01)).sum()),
        ),
        (
            "unparseable_signup_date",
            int(pd.to_datetime(data["signup_date"], errors="coerce").isna().sum()),
        ),
        (
            "unknown_plan_id",
            int((~missing("plan_id") & ~data["plan_id"].isin(plans["plan_id"])).sum()),
        ),
    ]

    pd.DataFrame(values, columns=["check", "value"]).to_csv(
        "outputs/audit_report.csv", index=False
    )


def clean_subscribers(raw, plans):
    df = raw.copy().reset_index(drop=True)
    df["_file_order"] = range(len(df))

    # Trim and collapse repeated spaces.
    for col in df.columns:
        df[col] = (
            df[col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
        )

    # Convert placeholders to missing, except cancellation_reason.
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].mask(df[col].isin(MISSING), np.nan)

    # Standardize text fields.
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (
        df["contract"].str.lower().str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )
    df["city"] = df["city"].str.title()

    # Remove exact duplicates, then retain latest subscriber record.
    exact_dropped = int(df.drop(columns=["_file_order"]).duplicated().sum())
    df = df.drop_duplicates(
        subset=[c for c in df.columns if c != "_file_order"],
        keep="first",
    )

    before_key = len(df)
    df = df.sort_values(
        ["last_updated", "_file_order"], kind="stable"
    ).drop_duplicates("subscriber_id", keep="last")
    stale_dropped = before_key - len(df)

    # Reject missing or unknown plans.
    valid_plans = set(plans["plan_id"])
    rejected = []

    for _, row in df.iterrows():
        if pd.isna(row["plan_id"]):
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "missing_plan_id",
            })
        elif row["plan_id"] not in valid_plans:
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "unknown_plan_id",
            })

    df = df[df["plan_id"].isin(valid_plans)].copy()

    # Convert numeric columns.
    numeric_cols = [
        "tenure_months", "monthly_charges_inr",
        "support_calls_30d", "total_billed_inr",
        "retention_offer_declined", "churned",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Invalid values become missing.
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # Track imputations.
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    # Median imputation.
    tenure_median = df["tenure_months"].median()
    support_median = df["support_calls_30d"].median()

    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(support_median)

    for plan_id in df["plan_id"].unique():
        mask = (
            (df["plan_id"] == plan_id)
            & df["monthly_charges_inr"].isna()
        )
        plan_median = df.loc[
            df["plan_id"] == plan_id, "monthly_charges_inr"
        ].median()
        df.loc[mask, "monthly_charges_inr"] = plan_median

    # Parse signup date.
    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    # Flag billing mismatches only when neither value was imputed.
    comparable = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
        & df["total_billed_inr"].notna()
    )
    df["billing_mismatch"] = False
    df.loc[comparable, "billing_mismatch"] = (
        (
            df.loc[comparable, "total_billed_inr"]
            - df.loc[comparable, "tenure_months"]
            * df.loc[comparable, "monthly_charges_inr"]
        ).abs() > 0.01
    )

    # Final output columns and data types.
    df = df.sort_values("subscriber_id").reset_index(drop=True)

    for col in ["tenure_months", "support_calls_30d",
                "retention_offer_declined", "churned"]:
        df[col] = df[col].fillna(0).astype(int)

    df["monthly_charges_inr"] = df["monthly_charges_inr"].round(2)

    return df[OUTPUT_COLUMNS].copy(), rejected, {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
    }


def run_cleaning(raw, plans):
    subscribers, rejected, log = clean_subscribers(raw, plans)

    subscribers.to_csv("data/clean/subscribers.csv", index=False)

    valid_ids = set(subscribers["subscriber_id"])

    # Fetch tickets through the mock API.
    tickets, _ = fetch_all(
        MockTicketAPI(),
        per_page=50,
        sleep=lambda seconds: None,
    )
    ticket_df = pd.DataFrame(tickets)

    rejected_tickets = []
    if not ticket_df.empty:
        orphan_mask = ~ticket_df["subscriber_id"].isin(valid_ids)

        for _, row in ticket_df[orphan_mask].iterrows():
            rejected_tickets.append({
                "entity": "ticket",
                "record_id": row["ticket_id"],
                "reason": "orphan_subscriber",
            })

        ticket_df = ticket_df[~orphan_mask].copy()
        ticket_df["created_at"] = (
            pd.to_datetime(ticket_df["created_at"], errors="coerce")
            .dt.strftime("%Y-%m-%d %H:%M:%S")
            .fillna("")
        )
        ticket_df["resolution_hours"] = ticket_df[
            "resolution_hours"
        ].apply(lambda x: "" if pd.isna(x) else x)
        ticket_df = ticket_df.sort_values("ticket_id")
        ticket_df.to_csv("data/clean/tickets.csv", index=False)

    # Filter monthly usage.
    usage = pd.read_csv(
        "data/monthly_usage.csv", dtype=str, keep_default_na=False
    )
    orphan_usage = usage[~usage["subscriber_id"].isin(valid_ids)]

    rejected_usage = [
        {
            "entity": "monthly_usage",
            "record_id": f"{row.subscriber_id}|{row.month}",
            "reason": "orphan_subscriber",
        }
        for row in orphan_usage.itertuples(index=False)
    ]

    usage = usage[usage["subscriber_id"].isin(valid_ids)].copy()
    usage = usage.sort_values(["subscriber_id", "month"])
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    all_rejected = rejected + rejected_tickets + rejected_usage
    pd.DataFrame(
        all_rejected,
        columns=["entity", "record_id", "reason"],
    ).to_csv("outputs/rejected_rows.csv", index=False)

    log.update({
        "subscribers_out": len(subscribers),
        "tickets_out": len(ticket_df),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
    })

    return subscribers, log


def write_validation_report():
    from schema_check import SCHEMA, validate_record

    report = []

    for stage, path in [
        ("raw", "data/raw_subscribers.csv"),
        ("clean", "data/clean/subscribers.csv"),
    ]:
        data = pd.read_csv(path, dtype=str, keep_default_na=False)
        counts = {}
        rows_with_violations = 0

        for _, row in data.iterrows():
            violations = validate_record(row.to_dict(), SCHEMA)
            if violations:
                rows_with_violations += 1
            for field, rule in violations:
                counts[(field, rule)] = counts.get((field, rule), 0) + 1

        for (field, rule), count in sorted(counts.items()):
            report.append({
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": count,
            })

        report.append({
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_violations,
        })

    pd.DataFrame(
        report,
        columns=["stage", "field", "rule", "violations"],
    ).to_csv("outputs/validation_report.csv", index=False)


def run_imputation_experiment(raw, cleaned):
    raw = raw.copy()
    raw["monthly_charges_inr"] = pd.to_numeric(
        raw["monthly_charges_inr"], errors="coerce"
    )
    raw["tenure_months"] = pd.to_numeric(
        raw["tenure_months"], errors="coerce"
    )

    valid_raw = raw[
        raw["monthly_charges_inr"].notna()
        & (raw["monthly_charges_inr"] > 0)
        & raw["plan_id"].notna()
        & raw["plan_id"].isin(cleaned["plan_id"])
    ].copy()

    # Keep the latest raw record for each subscriber.
    valid_raw = valid_raw.drop_duplicates("subscriber_id", keep="last")
    valid_raw = valid_raw.sort_values("subscriber_id")

    actual = valid_raw["monthly_charges_inr"].to_numpy()
    plan_ids = valid_raw["plan_id"].to_numpy()

    rng = random.Random(7)
    hidden_indices = rng.sample(range(len(actual)), 200)
    hidden_set = set(hidden_indices)

    training_indices = [
        i for i in range(len(actual)) if i not in hidden_set
    ]

    train_values = actual[training_indices]
    global_mean = float(np.mean(train_values))
    global_median = float(np.median(train_values))

    plan_medians = {}
    for plan in set(plan_ids):
        values = [
            actual[i] for i in training_indices if plan_ids[i] == plan
        ]
        plan_medians[plan] = float(np.median(values))

    results = []
    for strategy, predictions in [
        ("global_mean", [global_mean] * 200),
        ("global_median", [global_median] * 200),
        (
            "plan_median",
            [plan_medians[plan_ids[i]] for i in hidden_indices],
        ),
    ]:
        mae = float(np.mean([
            abs(actual[i] - predictions[j])
            for j, i in enumerate(hidden_indices)
        ]))
        results.append({"strategy": strategy, "mae_inr": round(mae, 2)})

    pd.DataFrame(results).to_csv(
        "outputs/imputation_experiment.csv", index=False
    )


def main():
    raw = read_raw()
    plans = pd.read_csv(
        "data/plans.csv", dtype=str, keep_default_na=False
    )

    write_audit(raw, plans)

    # Two complete runs to verify reproducibility.
    subscribers, log = run_cleaning(raw, plans)
    with open("data/clean/subscribers.csv", "rb") as file:
        hash1 = hashlib.sha256(file.read()).hexdigest()

    subscribers, log = run_cleaning(raw, plans)
    with open("data/clean/subscribers.csv", "rb") as file:
        hash2 = hashlib.sha256(file.read()).hexdigest()

    log["sha256_run1"] = hash1
    log["sha256_run2"] = hash2

    with open("outputs/clean_log.json", "w", encoding="utf-8") as file:
        json.dump(log, file, indent=4)

    write_validation_report()
    run_imputation_experiment(raw, subscribers)

    print("Cleaning completed.")
    print("Subscribers:", len(subscribers))
    print("Reproducible hashes match:", hash1 == hash2)


if __name__ == "__main__":
    main()
