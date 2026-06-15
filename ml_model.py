"""Dependency-free customer churn model utilities.

The project intentionally avoids third-party packages so it can run on a fresh
Python install. The model is a small logistic regression classifier trained on a
synthetic telecom-style customer dataset.
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "churn_model.json"
DATA_PATH = BASE_DIR / "data" / "customer_churn_sample.csv"


NUMERIC_FIELDS = {
    "tenure_months": {"label": "Tenure", "unit": "months", "min": 0, "max": 72, "default": 18},
    "monthly_charges": {"label": "Monthly charges", "unit": "USD", "min": 20, "max": 130, "default": 79},
    "support_tickets": {"label": "Support tickets", "unit": "last 90 days", "min": 0, "max": 12, "default": 2},
    "late_payments": {"label": "Late payments", "unit": "last year", "min": 0, "max": 8, "default": 1},
    "satisfaction_score": {"label": "Satisfaction", "unit": "1-10", "min": 1, "max": 10, "default": 6},
    "usage_gb": {"label": "Data usage", "unit": "GB/month", "min": 0, "max": 1000, "default": 280},
}

CATEGORICAL_FIELDS = {
    "contract": {
        "label": "Contract",
        "options": ["Month-to-month", "One year", "Two year"],
        "default": "Month-to-month",
    },
    "internet_service": {
        "label": "Internet service",
        "options": ["DSL", "Fiber optic", "None"],
        "default": "Fiber optic",
    },
    "payment_method": {
        "label": "Payment method",
        "options": ["Bank transfer", "Credit card", "Electronic check", "Mailed check"],
        "default": "Electronic check",
    },
    "online_security": {
        "label": "Online security",
        "options": ["Yes", "No", "No internet service"],
        "default": "No",
    },
    "tech_support": {
        "label": "Tech support",
        "options": ["Yes", "No", "No internet service"],
        "default": "No",
    },
}

BINARY_FIELDS = {
    "senior_citizen": {"label": "Senior citizen", "default": 0},
    "partner": {"label": "Has partner", "default": 0},
    "dependents": {"label": "Has dependents", "default": 0},
    "paperless_billing": {"label": "Paperless billing", "default": 1},
    "auto_pay": {"label": "Auto-pay enabled", "default": 0},
}


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def default_customer() -> dict[str, Any]:
    customer: dict[str, Any] = {}
    for field, config in NUMERIC_FIELDS.items():
        customer[field] = config["default"]
    for field, config in CATEGORICAL_FIELDS.items():
        customer[field] = config["default"]
    for field, config in BINARY_FIELDS.items():
        customer[field] = config["default"]
    return customer


def normalize_customer(raw: dict[str, Any]) -> dict[str, Any]:
    customer = default_customer()
    customer.update(raw or {})

    for field, config in NUMERIC_FIELDS.items():
        try:
            value = float(customer[field])
        except (TypeError, ValueError):
            value = float(config["default"])
        if field in {"tenure_months", "support_tickets", "late_payments"}:
            value = int(round(value))
        customer[field] = clamp(value, float(config["min"]), float(config["max"]))

    for field, config in CATEGORICAL_FIELDS.items():
        if customer[field] not in config["options"]:
            customer[field] = config["default"]

    for field in BINARY_FIELDS:
        value = customer[field]
        if isinstance(value, str):
            customer[field] = 1 if value.lower() in {"1", "true", "yes", "on"} else 0
        else:
            customer[field] = 1 if value else 0

    return customer


def true_churn_probability(customer: dict[str, Any]) -> float:
    """Synthetic ground-truth used to label generated training rows."""

    c = normalize_customer(customer)
    logit = -0.55
    logit += -0.060 * c["tenure_months"]
    logit += 0.022 * (c["monthly_charges"] - 70)
    logit += 0.185 * c["support_tickets"]
    logit += 0.230 * c["late_payments"]
    logit += -0.360 * (c["satisfaction_score"] - 5.5)
    logit += 0.0008 * (c["usage_gb"] - 250)

    if c["contract"] == "Month-to-month":
        logit += 1.05
    elif c["contract"] == "One year":
        logit -= 0.50
    else:
        logit -= 0.95

    if c["internet_service"] == "Fiber optic":
        logit += 0.46
    elif c["internet_service"] == "None":
        logit -= 0.35

    if c["payment_method"] == "Electronic check":
        logit += 0.58
    elif c["payment_method"] == "Credit card":
        logit -= 0.20
    elif c["payment_method"] == "Bank transfer":
        logit -= 0.12

    if c["online_security"] == "Yes":
        logit -= 0.54
    elif c["online_security"] == "No":
        logit += 0.34

    if c["tech_support"] == "Yes":
        logit -= 0.64
    elif c["tech_support"] == "No":
        logit += 0.48

    logit += 0.28 if c["senior_citizen"] else 0
    logit -= 0.22 if c["partner"] else 0
    logit -= 0.30 if c["dependents"] else 0
    logit += 0.26 if c["paperless_billing"] else 0
    logit -= 0.48 if c["auto_pay"] else 0
    return sigmoid(logit)


def generate_customer(rng: random.Random, customer_id: int) -> dict[str, Any]:
    internet_service = rng.choices(["DSL", "Fiber optic", "None"], weights=[0.36, 0.48, 0.16])[0]
    if internet_service == "Fiber optic":
        monthly_charges = rng.gauss(91, 16)
        usage_gb = rng.gauss(420, 170)
    elif internet_service == "DSL":
        monthly_charges = rng.gauss(61, 13)
        usage_gb = rng.gauss(180, 85)
    else:
        monthly_charges = rng.gauss(30, 6)
        usage_gb = rng.gauss(16, 10)

    contract = rng.choices(["Month-to-month", "One year", "Two year"], weights=[0.55, 0.25, 0.20])[0]
    tenure_bias = {"Month-to-month": 0.85, "One year": 1.10, "Two year": 1.30}[contract]
    tenure_months = int(clamp(rng.triangular(0, 72, 22 * tenure_bias), 0, 72))

    satisfaction = clamp(rng.gauss(6.8, 1.8), 1, 10)
    support_tickets = int(clamp(rng.expovariate(0.55), 0, 12))
    late_payments = int(clamp(rng.expovariate(0.75), 0, 8))
    auto_pay = 1 if rng.random() < (0.56 if contract != "Month-to-month" else 0.35) else 0

    if internet_service == "None":
        online_security = "No internet service"
        tech_support = "No internet service"
    else:
        online_security = "Yes" if rng.random() < 0.37 else "No"
        tech_support = "Yes" if rng.random() < 0.34 else "No"

    row = {
        "customer_id": f"CUST-{customer_id:05d}",
        "tenure_months": tenure_months,
        "monthly_charges": round(clamp(monthly_charges, 20, 130), 2),
        "support_tickets": support_tickets,
        "late_payments": late_payments,
        "satisfaction_score": round(satisfaction, 1),
        "usage_gb": round(clamp(usage_gb, 0, 1000), 1),
        "contract": contract,
        "internet_service": internet_service,
        "payment_method": rng.choices(
            ["Bank transfer", "Credit card", "Electronic check", "Mailed check"],
            weights=[0.22, 0.28, 0.36, 0.14],
        )[0],
        "online_security": online_security,
        "tech_support": tech_support,
        "senior_citizen": 1 if rng.random() < 0.17 else 0,
        "partner": 1 if rng.random() < 0.48 else 0,
        "dependents": 1 if rng.random() < 0.31 else 0,
        "paperless_billing": 1 if rng.random() < 0.62 else 0,
        "auto_pay": auto_pay,
    }
    row["total_charges"] = round(row["monthly_charges"] * max(row["tenure_months"], 1), 2)

    probability = true_churn_probability(row)
    noisy_probability = clamp(sigmoid(math.log(probability / (1 - probability)) + rng.gauss(0, 0.55)), 0.02, 0.98)
    row["churn"] = 1 if rng.random() < noisy_probability else 0
    return row


def generate_dataset(size: int = 1600, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [generate_customer(rng, index + 1) for index in range(size)]


def write_dataset(rows: Iterable[dict[str, Any]], path: Path = DATA_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_dataset(path: Path = DATA_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for field in NUMERIC_FIELDS:
            row[field] = float(row[field])
        for field in BINARY_FIELDS:
            row[field] = int(row[field])
        row["churn"] = int(row["churn"])
    return rows


def feature_names() -> list[str]:
    names = list(NUMERIC_FIELDS.keys())
    for field, config in CATEGORICAL_FIELDS.items():
        names.extend(f"{field}={option}" for option in config["options"])
    names.extend(BINARY_FIELDS.keys())
    return names


def numeric_stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for field in NUMERIC_FIELDS:
        values = [float(row[field]) for row in rows]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        stats[field] = {"mean": mean, "std": math.sqrt(variance) or 1.0}
    return stats


def encode_customer(customer: dict[str, Any], stats: dict[str, dict[str, float]]) -> list[float]:
    c = normalize_customer(customer)
    vector: list[float] = []
    for field in NUMERIC_FIELDS:
        vector.append((float(c[field]) - stats[field]["mean"]) / stats[field]["std"])
    for field, config in CATEGORICAL_FIELDS.items():
        vector.extend(1.0 if c[field] == option else 0.0 for option in config["options"])
    for field in BINARY_FIELDS:
        vector.append(float(c[field]))
    return vector


def dot(values: list[float], weights: list[float]) -> float:
    return sum(value * weight for value, weight in zip(values, weights))


def accuracy_metrics(scores: list[float], labels: list[int]) -> dict[str, float]:
    predictions = [1 if score >= 0.5 else 0 for score in scores]
    tp = sum(1 for pred, label in zip(predictions, labels) if pred == 1 and label == 1)
    tn = sum(1 for pred, label in zip(predictions, labels) if pred == 0 and label == 0)
    fp = sum(1 for pred, label in zip(predictions, labels) if pred == 1 and label == 0)
    fn = sum(1 for pred, label in zip(predictions, labels) if pred == 0 and label == 1)

    accuracy = (tp + tn) / max(len(labels), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-9)
    auc = roc_auc(scores, labels)
    churn_rate = sum(labels) / max(len(labels), 1)
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "test_churn_rate": round(churn_rate, 4),
    }


def roc_auc(scores: list[float], labels: list[int]) -> float:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return 0.5

    pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum = 0.0
    rank = 1
    index = 0
    while index < len(pairs):
        tie_end = index
        while tie_end + 1 < len(pairs) and pairs[tie_end + 1][0] == pairs[index][0]:
            tie_end += 1
        average_rank = (rank + rank + (tie_end - index)) / 2
        rank_sum += average_rank * sum(1 for _, label in pairs[index : tie_end + 1] if label == 1)
        rank += tie_end - index + 1
        index = tie_end + 1
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


@dataclass
class TrainingResult:
    model: dict[str, Any]
    rows: list[dict[str, Any]]


def train_model(rows: list[dict[str, Any]], seed: int = 7) -> dict[str, Any]:
    if len(rows) < 100:
        raise ValueError("At least 100 rows are required to train the model.")

    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    split_index = int(len(shuffled) * 0.78)
    train_rows = shuffled[:split_index]
    test_rows = shuffled[split_index:]
    stats = numeric_stats(train_rows)
    names = feature_names()
    x_train = [encode_customer(row, stats) for row in train_rows]
    y_train = [int(row["churn"]) for row in train_rows]
    x_test = [encode_customer(row, stats) for row in test_rows]
    y_test = [int(row["churn"]) for row in test_rows]

    weights = [0.0 for _ in names]
    intercept = 0.0
    learning_rate = 0.12
    l2 = 0.002
    epochs = 760

    for epoch in range(epochs):
        grad_w = [0.0 for _ in names]
        grad_b = 0.0
        for vector, label in zip(x_train, y_train):
            prediction = sigmoid(intercept + dot(vector, weights))
            error = prediction - label
            grad_b += error
            for i, value in enumerate(vector):
                grad_w[i] += error * value

        n = len(x_train)
        rate = learning_rate / (1.0 + epoch / 900)
        intercept -= rate * grad_b / n
        for i in range(len(weights)):
            grad = (grad_w[i] / n) + (l2 * weights[i])
            weights[i] -= rate * grad

    test_scores = [sigmoid(intercept + dot(vector, weights)) for vector in x_test]
    train_scores = [sigmoid(intercept + dot(vector, weights)) for vector in x_train]
    metrics = accuracy_metrics(test_scores, y_test)
    train_metrics = accuracy_metrics(train_scores, y_train)

    importances = sorted(
        (
            {"feature": name, "weight": round(weight, 5), "abs_weight": round(abs(weight), 5)}
            for name, weight in zip(names, weights)
        ),
        key=lambda item: item["abs_weight"],
        reverse=True,
    )

    model = {
        "version": "1.0",
        "algorithm": "Standard-library logistic regression",
        "trained_on_rows": len(train_rows),
        "tested_on_rows": len(test_rows),
        "feature_names": names,
        "weights": weights,
        "intercept": intercept,
        "numeric_stats": stats,
        "schema": {
            "numeric": NUMERIC_FIELDS,
            "categorical": CATEGORICAL_FIELDS,
            "binary": BINARY_FIELDS,
        },
        "metrics": metrics,
        "train_metrics": train_metrics,
        "top_importances": importances[:12],
    }
    return model


def train_and_save_model(size: int = 1600, seed: int = 42) -> TrainingResult:
    rows = generate_dataset(size=size, seed=seed)
    model = train_model(rows, seed=seed + 1)
    write_dataset(rows)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("w", encoding="utf-8") as handle:
        json.dump(model, handle, indent=2)
    return TrainingResult(model=model, rows=rows)


def load_model(path: Path = MODEL_PATH) -> dict[str, Any]:
    if not path.exists():
        return train_and_save_model().model
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def display_name(feature_name: str) -> str:
    if "=" in feature_name:
        field, option = feature_name.split("=", 1)
        return f"{CATEGORICAL_FIELDS[field]['label']}: {option}"
    if feature_name in NUMERIC_FIELDS:
        return NUMERIC_FIELDS[feature_name]["label"]
    if feature_name in BINARY_FIELDS:
        return BINARY_FIELDS[feature_name]["label"]
    return feature_name.replace("_", " ").title()


def risk_level(probability: float) -> str:
    if probability >= 0.68:
        return "High"
    if probability >= 0.38:
        return "Medium"
    return "Low"


def retention_recommendations(customer: dict[str, Any], probability: float) -> list[dict[str, str]]:
    c = normalize_customer(customer)
    recommendations: list[dict[str, str]] = []

    if c["satisfaction_score"] <= 6:
        recommendations.append(
            {
                "title": "Service recovery call",
                "detail": "Assign a senior success owner and resolve the highest-friction issue within 48 hours.",
            }
        )
    if c["support_tickets"] >= 3 or c["tech_support"] == "No":
        recommendations.append(
            {
                "title": "Technical care package",
                "detail": "Offer proactive troubleshooting, tech support enrollment, and a follow-up quality check.",
            }
        )
    if c["contract"] == "Month-to-month":
        recommendations.append(
            {
                "title": "Term conversion offer",
                "detail": "Present a one-year plan with a loyalty credit and clearly framed savings.",
            }
        )
    if c["late_payments"] >= 2 or c["payment_method"] == "Electronic check" or not c["auto_pay"]:
        recommendations.append(
            {
                "title": "Billing stabilization",
                "detail": "Move the account to auto-pay or card billing and remove avoidable payment friction.",
            }
        )
    if c["monthly_charges"] >= 90:
        recommendations.append(
            {
                "title": "Plan value review",
                "detail": "Compare actual usage with the current plan and offer a right-sized bundle.",
            }
        )
    if c["tenure_months"] <= 6:
        recommendations.append(
            {
                "title": "New-customer onboarding",
                "detail": "Schedule a first-value check-in and confirm the customer has activated core services.",
            }
        )
    if c["online_security"] == "No":
        recommendations.append(
            {
                "title": "Security bundle trial",
                "detail": "Add online security as a short trial to increase perceived service completeness.",
            }
        )

    if not recommendations:
        recommendations.append(
            {
                "title": "Maintain relationship cadence",
                "detail": "Keep the account on a light-touch success cadence and monitor satisfaction drift.",
            }
        )

    limit = 4 if probability >= 0.68 else 3
    return recommendations[:limit]


def predict_churn(customer: dict[str, Any], model: dict[str, Any] | None = None) -> dict[str, Any]:
    model = model or load_model()
    normalized = normalize_customer(customer)
    vector = encode_customer(normalized, model["numeric_stats"])
    score = model["intercept"] + dot(vector, model["weights"])
    probability = sigmoid(score)
    feature_contributions = []
    for name, value, weight in zip(model["feature_names"], vector, model["weights"]):
        contribution = value * weight
        if abs(contribution) < 0.025:
            continue
        feature_contributions.append(
            {
                "feature": name,
                "label": display_name(name),
                "value": round(value, 4),
                "contribution": round(contribution, 4),
                "direction": "risk" if contribution > 0 else "protective",
            }
        )
    feature_contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)

    return {
        "customer": normalized,
        "churn_probability": round(probability, 4),
        "risk_level": risk_level(probability),
        "drivers": feature_contributions[:8],
        "recommendations": retention_recommendations(normalized, probability),
        "score": round(score, 4),
    }


def model_summary(model: dict[str, Any] | None = None) -> dict[str, Any]:
    model = model or load_model()
    return {
        "algorithm": model["algorithm"],
        "metrics": model["metrics"],
        "train_metrics": model.get("train_metrics", {}),
        "trained_on_rows": model["trained_on_rows"],
        "tested_on_rows": model["tested_on_rows"],
        "schema": model["schema"],
        "top_importances": model["top_importances"],
    }
