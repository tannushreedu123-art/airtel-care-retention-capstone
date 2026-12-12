import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from charts import (
    chart_city_bar,
    chart_resolution_hist,
    chart_corr_heatmap,
)


def test_chart_city_bar():
    tickets = pd.read_csv("data/clean/tickets.csv")
    fig = chart_city_bar(tickets)

    try:
        ax = fig.axes[0]
        assert any(char.isdigit() for char in ax.get_title())
        assert ax.get_ylim()[0] == 0
        assert ax.get_legend() is None
        assert len(ax.patches) == 4
    finally:
        plt.close(fig)


def test_chart_resolution_hist():
    tickets = pd.read_csv("data/clean/tickets.csv")
    fig = chart_resolution_hist(tickets)

    try:
        ax = fig.axes[0]
        assert any(char.isdigit() for char in ax.get_title())
        assert len(ax.patches) > 5
    finally:
        plt.close(fig)


def test_chart_corr_heatmap():
    features = pd.read_csv("outputs/subscriber_features.csv")
    fig = chart_corr_heatmap(features)

    try:
        ax = fig.axes[0]
        assert any(char.isdigit() for char in ax.get_title())
        assert len(ax.collections) > 0
    finally:
        plt.close(fig)
