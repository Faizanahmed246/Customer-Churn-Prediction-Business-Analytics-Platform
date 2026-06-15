"""Customer churn prediction web app with zannAI assistant."""

from __future__ import annotations

import csv
import json
import mimetypes
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ml_model import DATA_PATH, default_customer, load_model, model_summary, predict_churn, read_dataset


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL = load_model()


def json_response(handler: SimpleHTTPRequestHandler, payload: object, status: int = 200) -> None:
    body = json.dumps(payload, indent=2).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def parse_json_body(handler: SimpleHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    if length == 0:
        return {}
    raw = handler.rfile.read(length).decode("utf-8")
    return json.loads(raw or "{}")


def csv_rows_from_text(text: str) -> list[dict]:
    rows = list(csv.DictReader(text.splitlines()))
    cleaned = []
    for row in rows:
        normalized: dict[str, object] = {}
        for key, value in row.items():
            if value is None:
                continue
            trimmed = value.strip()
            if trimmed == "":
                continue
            if key in {
                "tenure_months",
                "monthly_charges",
                "support_tickets",
                "late_payments",
                "satisfaction_score",
                "usage_gb",
            }:
                normalized[key] = float(trimmed)
            elif key in {"senior_citizen", "partner", "dependents", "paperless_billing", "auto_pay"}:
                normalized[key] = 1 if trimmed.lower() in {"1", "true", "yes", "on"} else 0
            else:
                normalized[key] = trimmed
        cleaned.append(normalized)
    return cleaned


def sample_customers(limit: int = 12) -> list[dict]:
    rows = read_dataset(DATA_PATH)
    if not rows:
        rows = []
    interesting = sorted(rows, key=lambda row: (row.get("churn", 0), row.get("late_payments", 0)), reverse=True)
    return interesting[:limit]


def assistant_reply(message: str, customer: dict | None = None, prediction: dict | None = None) -> dict[str, object]:
    text = (message or "").strip()
    lower = text.lower()
    customer = customer or default_customer()
    prediction = prediction or predict_churn(customer, MODEL)
    probability = prediction["churn_probability"]
    percent = round(probability * 100)
    level = prediction["risk_level"].lower()
    drivers = prediction["drivers"][:4]
    recommendations = prediction["recommendations"]

    if any(term in lower for term in ["why", "explain", "driver", "reason"]):
        if drivers:
            driver_text = "; ".join(
                f"{item['label']} is {item['direction']} ({item['contribution']:+.2f})" for item in drivers
            )
        else:
            driver_text = "the profile is balanced, so no single feature dominates the score"
        reply = (
            f"I estimate a {percent}% churn risk, which is {level}. "
            f"The strongest signals are: {driver_text}."
        )
    elif any(term in lower for term in ["reduce", "retention", "save", "action", "plan", "recommend"]):
        action_text = " ".join(f"{index + 1}. {item['title']}: {item['detail']}" for index, item in enumerate(recommendations))
        reply = f"My retention plan starts with {action_text}"
    elif any(term in lower for term in ["model", "accuracy", "metric", "train", "features"]):
        metrics = MODEL["metrics"]
        top = ", ".join(item["feature"] for item in MODEL["top_importances"][:5])
        reply = (
            "This app uses a local logistic regression model trained on synthetic telecom customers. "
            f"Test accuracy is {metrics['accuracy']:.1%}, F1 is {metrics['f1']:.1%}, and ROC AUC is {metrics['roc_auc']:.1%}. "
            f"The most influential learned fields include {top}."
        )
    elif any(term in lower for term in ["what if", "simulate", "scenario", "change"]):
        safer_customer = dict(customer)
        safer_customer["auto_pay"] = 1
        safer_customer["contract"] = "One year"
        safer_customer["tech_support"] = "Yes"
        safer_prediction = predict_churn(safer_customer, MODEL)
        delta = round((probability - safer_prediction["churn_probability"]) * 100)
        reply = (
            f"If the customer moved to auto-pay, accepted a one-year contract, and added tech support, "
            f"my estimate changes from {percent}% to {round(safer_prediction['churn_probability'] * 100)}%, "
            f"a {delta} point reduction."
        )
    elif any(term in lower for term in ["batch", "portfolio", "segment", "customers"]):
        reply = (
            "For a portfolio view, score the sample batch and prioritize high-risk accounts with low satisfaction, "
            "recent support tickets, month-to-month contracts, and payment friction."
        )
    elif not text:
        reply = "I am zannAI. Send me a customer question and I will answer from the current churn score."
    else:
        first_action = recommendations[0]
        reply = (
            f"I see a {percent}% churn risk for this customer. "
            f"The next best action is {first_action['title'].lower()}: {first_action['detail']}"
        )

    return {
        "name": "zannAI",
        "reply": reply,
        "context": {
            "risk_level": prediction["risk_level"],
            "churn_probability": probability,
        },
    }


class ChurnRequestHandler(SimpleHTTPRequestHandler):
    server_version = "ChurnPrediction/1.0"

    def log_message(self, format: str, *args: object) -> None:
        print(f"[server] {self.address_string()} - {format % args}")

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        if route == "/api/health":
            json_response(self, {"status": "ok", "app": "Customer Churn Prediction", "assistant": "zannAI"})
            return
        if route == "/api/model":
            json_response(self, model_summary(MODEL))
            return
        if route == "/api/sample-customers":
            json_response(self, {"customers": sample_customers()})
            return
        self.serve_static(route)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        try:
            body = parse_json_body(self)
            if route == "/api/predict":
                customer = body.get("customer", body)
                json_response(self, predict_churn(customer, MODEL))
                return
            if route == "/api/batch":
                customers = body.get("customers")
                if customers is None and body.get("csv"):
                    customers = csv_rows_from_text(body["csv"])
                customers = customers or []
                scored = []
                for index, customer in enumerate(customers[:250]):
                    prediction = predict_churn(customer, MODEL)
                    prediction["row_number"] = index + 1
                    scored.append(prediction)
                json_response(self, {"count": len(scored), "predictions": scored})
                return
            if route == "/api/assistant":
                customer = body.get("customer")
                prediction = body.get("prediction")
                message = body.get("message", "")
                json_response(self, assistant_reply(message, customer, prediction))
                return
            json_response(self, {"error": "Not found"}, status=404)
        except json.JSONDecodeError:
            json_response(self, {"error": "Invalid JSON body"}, status=400)
        except Exception as exc:  # Keep API errors visible during local development.
            json_response(self, {"error": str(exc)}, status=500)

    def serve_static(self, route: str) -> None:
        if route in {"", "/"}:
            path = FRONTEND_DIR / "index.html"
        else:
            safe_route = route.lstrip("/")
            if safe_route.startswith("frontend/"):
                safe_route = safe_route[len("frontend/") :]
            path = FRONTEND_DIR / safe_route

        try:
            path.resolve().relative_to(FRONTEND_DIR.resolve())
        except ValueError:
            json_response(self, {"error": "Forbidden"}, status=403)
            return

        if not path.exists() or not path.is_file():
            path = FRONTEND_DIR / "index.html"
        content = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), ChurnRequestHandler)
    print(f"Customer Churn Prediction is running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    selected_port = int(os.environ.get("PORT", sys.argv[1] if len(sys.argv) > 1 else 8000))
    run(port=selected_port)
