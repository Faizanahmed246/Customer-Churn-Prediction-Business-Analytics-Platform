# Customer Churn Prediction with zannAI

A complete, dependency-free machine learning web app for customer churn prediction.

The app includes:

- Synthetic telecom customer dataset generation.
- A logistic regression churn model implemented with the Python standard library.
- Local model artifact saved as `model/churn_model.json`.
- Browser dashboard for customer scoring, risk drivers, and retention actions.
- Batch scoring for a sample customer portfolio.
- zannAI, a local assistant that explains scores and recommends next actions.

## Run

```powershell
python train_model.py
python app.py
```

On Windows, you can also double-click or run:

```powershell
.\start_server.cmd
```

Open:

```text
http://127.0.0.1:8000
```

## Test

```powershell
python -m unittest discover -s tests
```

## Project Structure

```text
app.py                  Local web server and JSON API
ml_model.py             Dataset generation, training, scoring, explanations
train_model.py          Training entry point
frontend/index.html     App interface
frontend/styles.css     Responsive dashboard styling
frontend/app.js         Browser interactions and zannAI chat wiring
tests/test_model.py     Model behavior tests
data/                   Generated sample customer data
model/                  Generated model artifact
```

## Notes

This project does not require Flask, scikit-learn, pandas, NumPy, or internet access. It is designed to run with Python 3.10 or newer.
