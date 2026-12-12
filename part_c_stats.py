import json
import os

import numpy as np
import pandas as pd
from scipy import stats

OUTPUT_DIR = "outputs"
TICKETS_PATH = "data/clean/tickets.csv"
AGENTS_PATH = "data/agents.csv"
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def save_csv(dataframe, filename):
    dataframe.to_csv(
        os.path.join(OUTPUT_DIR, filename),
        index=False
    )


def load_closed_tickets():
    tickets = pd.read_csv(TICKETS_PATH)

    required = {
        "ticket_id", "subscriber_id", "created_at",
        "category", "channel", "priority", "city",
        "resolution_hours"
    }

    missing = required - set(tickets.columns)
    if missing:
        raise ValueError(f"Missing ticket columns: {sorted(missing)}")

    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"], errors="coerce"
    )
    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"], errors="coerce"
    )

    closed = tickets.dropna(
        subset=["resolution_hours"]
    ).copy()

    if closed.empty:
        raise ValueError("No closed tickets found.")

    return closed


def descriptive_and_outlier_stats(df):
    values = df["resolution_hours"]

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    population_std = values.std(ddof=0)

    descriptive = pd.DataFrame(
        [
            ("n", len(values)),
            ("mean", values.mean()),
            ("median", values.median()),
            ("std_sample", values.std(ddof=1)),
            ("std_population", population_std),
            ("skew", values.skew()),
            ("q1", q1),
            ("q3", q3),
        ],
        columns=["metric", "value"]
    )

    save_csv(descriptive, "descriptives.csv")

    outlier_rows = []

    for multiplier in [1.0, 1.5, 3.0]:
        upper_fence = q3 + multiplier * iqr
        count = int((values > upper_fence).sum())

        outlier_rows.append(
            ("IQR", multiplier, count)
        )

    z_scores = (values - values.mean()) / population_std

    outlier_rows.append(
        ("z-score", 3, int((z_scores.abs() > 3).sum()))
    )

    save_csv(
        pd.DataFrame(
            outlier_rows,
            columns=["method", "parameter", "count"]
        ),
        "outliers.csv"
    )


def calculate_city_tvd(sample, population):
    population_share = population["city"].value_counts(
        normalize=True
    )
    sample_share = sample["city"].value_counts(
        normalize=True
    )

    all_cities = population_share.index.union(
        sample_share.index
    )

    population_share = population_share.reindex(
        all_cities, fill_value=0
    )
    sample_share = sample_share.reindex(
        all_cities, fill_value=0
    )

    return float(
        0.5 * (population_share - sample_share).abs().sum()
    )


def sampling_and_clt(df):
    population_mean = df["resolution_hours"].mean()

    srs = df.sample(
        n=400,
        random_state=7
    )

    stratified = df.groupby(
        "city",
        group_keys=False
    ).sample(
        frac=400 / len(df),
        random_state=7
    )

    convenience = df.sort_values(
        ["city", "ticket_id"]
    ).head(400)

    sampling_rows = []

    for method, sample in [
        ("srs", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ]:
        sampling_rows.append({
            "method": method,
            "n": len(sample),
            "mean_error": abs(
                sample["resolution_hours"].mean()
                - population_mean
            ),
            "city_tvd": calculate_city_tvd(sample, df),
        })

    save_csv(
        pd.DataFrame(sampling_rows),
        "sampling.csv"
    )

    values = df["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)

    sample_means = np.array([
        rng.choice(
            values,
            size=50,
            replace=True
        ).mean()
        for _ in range(500)
    ])

    theoretical_se = values.std(ddof=0) / np.sqrt(50)
    empirical_sd = sample_means.std(ddof=1)

    clt_result = {
        "empirical_sd_of_means": float(empirical_sd),
        "theoretical_se": float(theoretical_se),
        "ratio": float(empirical_sd / theoretical_se),
        "skew_of_means": float(
            pd.Series(sample_means).skew()
        ),
        "skew_of_population": float(
            df["resolution_hours"].skew()
        ),
    }

    with open(
        os.path.join(OUTPUT_DIR, "clt.json"),
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(clt_result, file, indent=2)


def hypothesis_tests(df):
    rows = []
    alpha = 0.05

    values = df["resolution_hours"].to_numpy()

    # T1: One-sample t-test against 24 hours
    n1 = len(values)
    mean1 = values.mean()
    sd1 = values.std(ddof=1)

    t1 = (mean1 - 24) / (sd1 / np.sqrt(n1))
    p1 = 2 * stats.t.sf(abs(t1), df=n1 - 1)

    rows.append((
        "T1",
        "One-sample mean resolution time against 24 hours",
        t1,
        n1 - 1,
        p1,
        "reject_H0" if p1 < alpha else "fail_to_reject_H0"
    ))

    # T2: Weekday versus weekend
    weekday = df.loc[
        df["created_at"].dt.dayofweek < 5,
        "resolution_hours"
    ].to_numpy()

    weekend = df.loc[
        df["created_at"].dt.dayofweek >= 5,
        "resolution_hours"
    ].to_numpy()

    if len(weekday) < 2 or len(weekend) < 2:
        raise ValueError("Insufficient weekday/weekend observations.")

    n_weekday = len(weekday)
    n_weekend = len(weekend)

    t2 = (
        weekday.mean() - weekend.mean()
    ) / np.sqrt(
        weekday.var(ddof=1) / n_weekday
        + weekend.var(ddof=1) / n_weekend
    )

    df2 = n_weekday + n_weekend - 2
    p2 = 2 * stats.t.sf(abs(t2), df=df2)

    rows.append((
        "T2",
        "Weekday versus weekend mean resolution time",
        t2,
        df2,
        p2,
        "reject_H0" if p2 < alpha else "fail_to_reject_H0"
    ))

    # T3: Paired agent comparison
    agents = pd.read_csv(AGENTS_PATH)

    required_agent_columns = {
        "hours_before", "hours_after"
    }

    missing = required_agent_columns - set(agents.columns)
    if missing:
        raise ValueError(
            f"Missing agent columns: {sorted(missing)}"
        )

    differences = (
        agents["hours_before"] - agents["hours_after"]
    ).dropna().to_numpy()

    n3 = len(differences)

    t3 = differences.mean() / (
        differences.std(ddof=1) / np.sqrt(n3)
    )

    p3 = 2 * stats.t.sf(abs(t3), df=n3 - 1)

    rows.append((
        "T3",
        "Paired agent resolution hours before versus after",
        t3,
        n3 - 1,
        p3,
        "reject_H0" if p3 < alpha else "fail_to_reject_H0"
    ))

    # T4: One-way ANOVA across four metro cities
    city_groups = [
        df.loc[
            df["city"] == city,
            "resolution_hours"
        ].to_numpy()
        for city in METRO_CITIES
    ]

    if any(len(group) < 2 for group in city_groups):
        raise ValueError("Insufficient observations for city ANOVA.")

    f_stat, p4 = stats.f_oneway(*city_groups)

    rows.append((
        "T4",
        "Mean resolution time across four metro cities",
        f_stat,
        3,
        p4,
        "reject_H0" if p4 < alpha else "fail_to_reject_H0"
    ))

    # T5: Chi-square test of city and channel independence
    metro = df[df["city"].isin(METRO_CITIES)]

    contingency = pd.crosstab(
        metro["city"],
        metro["channel"]
    )

    chi2, p5, df5, expected = stats.chi2_contingency(
        contingency,
        correction=False
    )

    rows.append((
        "T5",
        "Independence of metro city and ticket channel",
        chi2,
        df5,
        p5,
        "reject_H0" if p5 < alpha else "fail_to_reject_H0"
    ))

    save_csv(
        pd.DataFrame(
            rows,
            columns=[
                "test_id", "description", "statistic",
                "df", "p_value", "decision"
            ]
        ),
        "hypothesis_tests.csv"
    )


def confidence_intervals(df):
    rows = []

    for city in METRO_CITIES:
        values = df.loc[
            df["city"] == city,
            "resolution_hours"
        ].to_numpy()

        n = len(values)

        if n < 2:
            raise ValueError(
                f"Insufficient observations for {city}."
            )

        mean = values.mean()
        standard_error = values.std(ddof=1) / np.sqrt(n)

        critical_value = stats.t.ppf(
            0.975,
            df=n - 1
        )

        margin = critical_value * standard_error

        rows.append({
            "city": city,
            "n": n,
            "mean": mean,
            "ci_low": mean - margin,
            "ci_high": mean + margin,
        })

    save_csv(
        pd.DataFrame(rows),
        "confidence_intervals.csv"
    )


def simulate_error_rates(df):
    values = df["resolution_hours"].to_numpy()
    population_mean = values.mean()

    scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160),
    ]

    rows = []

    for true_mean, sample_size in scenarios:
        shifted_values = values + (
            true_mean - population_mean
        )

        rng = np.random.default_rng(11)

        critical_value = stats.t.ppf(
            0.975,
            df=sample_size - 1
        )

        rejected = 0

        for _ in range(2000):
            sample = rng.choice(
                shifted_values,
                size=sample_size,
                replace=True
            )

            statistic = (
                sample.mean() - 24
            ) / (
                sample.std(ddof=1) / np.sqrt(sample_size)
            )

            if abs(statistic) > critical_value:
                rejected += 1

        rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejected / 2000,
        })

    save_csv(
        pd.DataFrame(rows),
        "error_rates.csv"
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    closed = load_closed_tickets()

    print("Closed tickets:", len(closed))

    descriptive_and_outlier_stats(closed)
    sampling_and_clt(closed)
    hypothesis_tests(closed)
    confidence_intervals(closed)
    simulate_error_rates(closed)

    print("Part C statistical outputs created successfully.")


if __name__ == "__main__":
    main()
