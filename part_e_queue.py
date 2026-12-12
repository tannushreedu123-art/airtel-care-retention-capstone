import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main():
    extractions = pd.read_csv(OUTPUTS / "extraction_results.csv")
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv")
    scores = pd.read_csv(OUTPUTS / "churn_scores.csv")
    features = pd.read_csv(OUTPUTS / "subscriber_features.csv")

    accepted = extractions.loc[
        extractions["status"] == "accepted"
    ].copy()

    queue = (
        accepted
        .merge(
            tickets[["ticket_id", "subscriber_id", "created_at"]],
            on="ticket_id",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            scores[["subscriber_id", "churn_probability", "risk_band"]],
            on="subscriber_id",
            how="inner",
            validate="many_to_one",
        )
    )

    if len(queue) != len(accepted):
        raise ValueError("Some accepted extractions could not be joined.")

    queue["created_at"] = pd.to_datetime(queue["created_at"])
    queue["urgency_order"] = queue["urgency"].map(URGENCY_ORDER)
    queue["risk_order"] = queue["risk_band"].map(RISK_ORDER)

    if queue["urgency_order"].isna().any():
        raise ValueError("Unexpected urgency value found.")

    if queue["risk_order"].isna().any():
        raise ValueError("Unexpected risk band found.")

    urgency_only = queue.sort_values(
        ["urgency_order", "created_at", "ticket_id"],
        kind="stable",
    ).head(25)

    risk_aware = queue.sort_values(
        ["urgency_order", "risk_order", "created_at", "ticket_id"],
        kind="stable",
    ).head(25)

    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]

    risk_aware[output_columns].to_csv(
        OUTPUTS / "priority_queue.csv",
        index=False,
    )

    churn_lookup = features.set_index("subscriber_id")["churned"]
    base_churn_rate = float(features["churned"].mean())

    def queue_metrics(frame):
        distinct_ids = frame["subscriber_id"].drop_duplicates()
        return (
            int(len(distinct_ids)),
            float(churn_lookup.loc[distinct_ids].mean()),
        )

    urgency_count, urgency_rate = queue_metrics(urgency_only)
    risk_count, risk_rate = queue_metrics(risk_aware)

    results = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": urgency_count,
        "urgency_only_churn_rate": round(urgency_rate, 4),
        "risk_aware_distinct_subscribers": risk_count,
        "risk_aware_churn_rate": round(risk_rate, 4),
        "risk_aware_lift": round(risk_rate / base_churn_rate, 2),
        "urgency_only_low_band_tickets": int(
            (urgency_only["risk_band"] == "Low").sum()
        ),
    }

    with (OUTPUTS / "queue_evaluation.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Accepted extractions:", len(accepted))
    print("\nQueue evaluation:")
    print(json.dumps(results, indent=2))
    print("\nFirst five risk-aware queue entries:")
    print(risk_aware[output_columns].head().to_string(index=False))


if __name__ == "__main__":
    main()
