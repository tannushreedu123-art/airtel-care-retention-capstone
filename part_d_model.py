import json
import os
import time

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score, recall_score, f1_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


RANDOM_STATE = 42
DATA_PATH = "outputs/subscriber_features.csv"
OUTPUT_DIR = "outputs"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]


def load_data():
    df = pd.read_csv(DATA_PATH)

    # Missing ticket counts mean that no matching tickets were found.
    df[["tickets_90d", "high_priority_tickets"]] = (
        df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    )

    # Exclude the two known leakage candidates from clean features.
    clean = pd.get_dummies(
        df[NUMERIC_FEATURES + ["line", "contract"]],
        columns=["line", "contract"],
        drop_first=True,
        dtype=int,
    )

    if clean.shape[1] != 12:
        raise ValueError(
            f"Expected 12 clean features, found {clean.shape[1]}: "
            f"{clean.columns.tolist()}"
        )

    X = clean
    y = df["churned"].astype(int)

    return df, X, y


def make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    )


def save_json(path, data):
    with open(path, "w") as file:
        json.dump(data, file, indent=2)


def task_1_and_2(df, X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Lazy baseline: predict no churn for every test subscriber.
    lazy_predictions = np.zeros(len(y_test), dtype=int)

    baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(accuracy_score(y_test, lazy_predictions)),
        "lazy_recall": 0.0,
    }

    # Direction-free single-feature leakage scan.
    leakage_data = df[NUMERIC_FEATURES].copy()
    leakage_data["retention_offer_declined"] = (
        df["retention_offer_declined"].fillna(0).astype(int)
    )
    leakage_data["cancellation_reason"] = (
        df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(int)
    )

    leakage_rows = []

    for feature in leakage_data.columns:
        values = leakage_data[feature].astype(float).copy()

        if values.isna().any():
            values = values.fillna(values.median())

        auc = roc_auc_score(y, values)
        direction_free_auc = max(auc, 1 - auc)

        leakage_rows.append({
            "feature": feature,
            "single_feature_auc": direction_free_auc,
            "flagged": direction_free_auc >= 0.90,
        })

    leakage_scan = pd.DataFrame(leakage_rows)
    leakage_scan.to_csv(
        os.path.join(OUTPUT_DIR, "leakage_scan.csv"), index=False
    )

    # Compare clean logistic regression with the two leakage candidates.
    leak_features = leakage_data[
        ["retention_offer_declined", "cancellation_reason"]
    ]
    X_with_leaks = pd.concat([X, leak_features], axis=1)

    comparison_rows = []

    for variant, features in [
        ("clean", X),
        ("with_leaks", X_with_leaks),
    ]:
        model = make_lr()
        model.fit(features.iloc[X_train.index], y_train)

        probabilities = model.predict_proba(
            features.iloc[X_test.index]
        )[:, 1]

        coefficients = np.abs(model[-1].coef_[0])
        largest = float(coefficients.max())

        if variant == "with_leaks":
            other_coefficients = coefficients[:-2]
        else:
            other_coefficients = coefficients

        comparison_rows.append({
            "variant": variant,
            "test_auc": float(roc_auc_score(y_test, probabilities)),
            "largest_abs_coefficient": largest,
            "median_abs_other_coefficients": float(
                np.median(other_coefficients)
            ),
        })

    pd.DataFrame(comparison_rows).to_csv(
        os.path.join(OUTPUT_DIR, "leakage_model_comparison.csv"),
        index=False,
    )

    save_json(
        os.path.join(OUTPUT_DIR, "split_and_baseline.json"),
        baseline,
    )

    print("Task 1 and leakage checks completed.")
    print("Split and baseline:", baseline)
    print("\nLeakage scan:")
    print(leakage_scan.to_string(index=False))
    print("\nLeakage model comparison:")
    print(pd.DataFrame(comparison_rows).to_string(index=False))




def task_3_model_comparison(X, y):
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)),
        ("dt_entropy_d4", DecisionTreeClassifier(
            criterion="entropy", max_depth=4, random_state=RANDOM_STATE
        )),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE, n_jobs=-1)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE, n_jobs=-1)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE, n_jobs=-1)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
        ("gb_lr0.1", GradientBoostingClassifier(
            learning_rate=0.1, max_depth=3, n_estimators=100, random_state=RANDOM_STATE
        )),
        ("gb_lr0.5", GradientBoostingClassifier(
            learning_rate=0.5, max_depth=3, n_estimators=100, random_state=RANDOM_STATE
        )),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"f1": "f1", "auc": "roc_auc", "accuracy": "accuracy"}

    rows = []

    for name, estimator in models:
        print(f"Cross-validating {name}...", flush=True)
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            estimator,
        )

        result = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1,
        )

        auc_mean = float(np.mean(result["test_auc"]))
        auc_std = float(np.std(result["test_auc"], ddof=1))

        rows.append({
            "model": name,
            "cv_f1_mean": float(np.mean(result["test_f1"])),
            "cv_f1_std": float(np.std(result["test_f1"], ddof=1)),
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": float(np.mean(result["test_accuracy"])),
            "train_accuracy_mean": float(np.mean(result["train_accuracy"])),
            "fit_seconds_mean": float(np.mean(result["fit_time"])),
        })

    output = pd.DataFrame(rows)
    output.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    print("\nTask 3 model comparison completed.")
    print(output.to_string(index=False))




def task_4_imbalance(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Fit preprocessing only on training data.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    strategies = [
        ("none", LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ), X_train_scaled, y_train),
        ("class_weight_balanced", LogisticRegression(
            max_iter=1000, class_weight="balanced",
            random_state=RANDOM_STATE
        ), X_train_scaled, y_train),
    ]

    # SMOTE is applied only to the scaled training data.
    smote = SMOTE(random_state=RANDOM_STATE)
    X_smote, y_smote = smote.fit_resample(X_train_scaled, y_train)

    strategies.append((
        "smote",
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        X_smote,
        y_smote,
    ))

    rows = []

    for name, model, train_features, train_target in strategies:
        model.fit(train_features, train_target)
        predictions = model.predict(X_test_scaled)
        probabilities = model.predict_proba(X_test_scaled)[:, 1]

        rows.append({
            "strategy": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
        })

    output = pd.DataFrame(rows)
    output.to_csv(
        os.path.join(OUTPUT_DIR, "imbalance_comparison.csv"),
        index=False,
    )

    baseline_path = os.path.join(
        OUTPUT_DIR, "split_and_baseline.json"
    )
    with open(baseline_path, "r") as file:
        baseline = json.load(file)

    baseline["smote_train_rows"] = int(len(y_smote))
    baseline["smote_train_churners"] = int(y_smote.sum())

    save_json(baseline_path, baseline)

    print("\nTask 4 imbalance comparison completed.")
    print("SMOTE training rows:", len(y_smote))
    print("SMOTE training churners:", int(y_smote.sum()))
    print(output.to_string(index=False))




def task_5_threshold(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Fit the plain logistic regression pipeline on training rows only.
    model = make_lr()
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    actual = y_test.to_numpy()

    thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)
    rows = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        tp = int(((predictions == 1) & (actual == 1)).sum())
        fp = int(((predictions == 1) & (actual == 0)).sum())
        fn = int(((predictions == 0) & (actual == 1)).sum())

        precision = precision_score(
            actual, predictions, zero_division=0
        )
        recall = recall_score(
            actual, predictions, zero_division=0
        )
        f1 = f1_score(actual, predictions, zero_division=0)

        net_value = tp * 0.35 * 4800 - (tp + fp) * 500

        rows.append({
            "threshold": float(threshold),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "net_value_inr": float(net_value),
        })

    table = pd.DataFrame(rows)
    table.to_csv(
        os.path.join(OUTPUT_DIR, "threshold_table.csv"),
        index=False,
    )

    # idxmax returns the first maximum; thresholds are ascending,
    # so ties select the lower threshold.
    net_best = table.loc[table["net_value_inr"].idxmax()]
    f1_best = table.loc[table["f1"].idxmax()]

    chosen = {
        "threshold": float(net_best["threshold"]),
        "net_value_inr": float(net_best["net_value_inr"]),
        "f1_optimal_threshold": float(f1_best["threshold"]),
        "net_value_at_f1_optimal_inr": float(
            f1_best["net_value_inr"]
        ),
    }

    save_json(
        os.path.join(OUTPUT_DIR, "chosen_threshold.json"),
        chosen,
    )

    print("\
Task 5 threshold optimisation completed.")
    print(table.to_string(index=False))
    print("Chosen thresholds:", chosen)

def task_6_scoring(df, X, y):
    # Fit a clean logistic regression model on the training split
    # and export its standardized coefficients.
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    model = make_lr()
    model.fit(X_train, y_train)

    coefficients = pd.DataFrame({
        "feature": X.columns,
        "coefficient": model.named_steps["logisticregression"].coef_[0],
    })
    coefficients.to_csv(
        os.path.join(OUTPUT_DIR, "lr_coefficients.csv"),
        index=False,
    )

    # Generate out-of-fold probabilities for every subscriber.
    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    oof_probabilities = cross_val_predict(
        make_lr(),
        X,
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    with open(os.path.join(OUTPUT_DIR, "chosen_threshold.json")) as file:
        chosen = json.load(file)

    threshold = float(chosen["threshold"])

    risk_bands = np.where(
        oof_probabilities >= threshold,
        "High",
        np.where(oof_probabilities >= threshold / 2, "Medium", "Low"),
    )

    scores = pd.DataFrame({
        "subscriber_id": df["subscriber_id"].to_numpy(),
        "churn_probability": np.round(oof_probabilities, 4),
        "risk_band": risk_bands,
    })
    scores.to_csv(
        os.path.join(OUTPUT_DIR, "churn_scores.csv"),
        index=False,
    )

    band_order = ["High", "Medium", "Low"]
    rows_per_band = (
        scores["risk_band"]
        .value_counts()
        .reindex(band_order, fill_value=0)
        .to_dict()
    )

    churn_rate_per_band = (
        pd.DataFrame({
            "risk_band": risk_bands,
            "churned": y.to_numpy(),
        })
        .groupby("risk_band")["churned"]
        .mean()
        .reindex(band_order)
        .fillna(0)
        .to_dict()
    )

    summary = {
        "oof_roc_auc": float(roc_auc_score(y, oof_probabilities)),
        "threshold": threshold,
        "rows_per_band": {
            key: int(value) for key, value in rows_per_band.items()
        },
        "churn_rate_per_band": {
            key: float(value) for key, value in churn_rate_per_band.items()
        },
    }

    save_json(
        os.path.join(OUTPUT_DIR, "churn_scores_summary.json"),
        summary,
    )

    print("Task 6 out-of-fold scoring completed.")
    print("Coefficient rows:", len(coefficients))
    print("Scored subscribers:", len(scores))
    print("Scoring summary:", summary)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df, X, y = load_data()

    print("Subscribers:", len(df))
    print("Churn counts:", y.value_counts().sort_index().to_dict())
    print("Clean feature count:", X.shape[1])
    print("Clean features:", X.columns.tolist())

    task_1_and_2(df, X, y)
    task_3_model_comparison(X, y)
    task_4_imbalance(X, y)
    task_5_threshold(X, y)
    task_6_scoring(df, X, y)


if __name__ == "__main__":
    main()
