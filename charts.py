import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    data = tickets.copy()
    data["resolution_hours"] = pd.to_numeric(
        data["resolution_hours"], errors="coerce"
    )
    data = data.dropna(subset=["resolution_hours"])
    data = data[data["city"].isin(METRO_CITIES)]

    means = data.groupby("city")["resolution_hours"].mean()
    means = means.reindex(METRO_CITIES)

    fig, ax = plt.subplots(figsize=(9, 5))
    means.plot(kind="bar", ax=ax)
    ax.set_title("Mean resolution time across 4 metro cities")
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution hours")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=0)
    return fig


def chart_resolution_hist(tickets):
    values = pd.to_numeric(
        tickets["resolution_hours"], errors="coerce"
    ).dropna()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(values, bins=30)
    ax.set_title(
        f"Closed-ticket resolution distribution (n={len(values)})"
    )
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Number of tickets")
    return fig


def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include="number")
    correlation = numeric.corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        annot=False,
        ax=ax
    )
    ax.set_title(
        f"Subscriber feature correlations ({len(numeric.columns)} features)"
    )
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    return fig
