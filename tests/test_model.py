import unittest

from ml_model import generate_dataset, predict_churn, train_model


class ChurnModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = generate_dataset(size=240, seed=123)
        cls.model = train_model(rows, seed=124)

    def test_prediction_has_expected_shape(self):
        prediction = predict_churn(
            {
                "tenure_months": 8,
                "monthly_charges": 95,
                "support_tickets": 4,
                "late_payments": 2,
                "satisfaction_score": 4,
                "usage_gb": 460,
                "contract": "Month-to-month",
                "internet_service": "Fiber optic",
                "payment_method": "Electronic check",
                "online_security": "No",
                "tech_support": "No",
                "senior_citizen": 1,
                "partner": 0,
                "dependents": 0,
                "paperless_billing": 1,
                "auto_pay": 0,
            },
            self.model,
        )
        self.assertGreaterEqual(prediction["churn_probability"], 0)
        self.assertLessEqual(prediction["churn_probability"], 1)
        self.assertIn(prediction["risk_level"], {"Low", "Medium", "High"})
        self.assertGreater(len(prediction["drivers"]), 0)
        self.assertGreater(len(prediction["recommendations"]), 0)

    def test_safer_customer_scores_lower_than_risky_customer(self):
        risky = {
            "tenure_months": 4,
            "monthly_charges": 105,
            "support_tickets": 5,
            "late_payments": 3,
            "satisfaction_score": 3,
            "usage_gb": 580,
            "contract": "Month-to-month",
            "internet_service": "Fiber optic",
            "payment_method": "Electronic check",
            "online_security": "No",
            "tech_support": "No",
            "senior_citizen": 1,
            "partner": 0,
            "dependents": 0,
            "paperless_billing": 1,
            "auto_pay": 0,
        }
        safe = {
            "tenure_months": 60,
            "monthly_charges": 58,
            "support_tickets": 0,
            "late_payments": 0,
            "satisfaction_score": 9,
            "usage_gb": 120,
            "contract": "Two year",
            "internet_service": "DSL",
            "payment_method": "Credit card",
            "online_security": "Yes",
            "tech_support": "Yes",
            "senior_citizen": 0,
            "partner": 1,
            "dependents": 1,
            "paperless_billing": 0,
            "auto_pay": 1,
        }
        risky_score = predict_churn(risky, self.model)["churn_probability"]
        safe_score = predict_churn(safe, self.model)["churn_probability"]
        self.assertGreater(risky_score, safe_score)


if __name__ == "__main__":
    unittest.main()
