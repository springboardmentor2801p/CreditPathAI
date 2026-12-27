# CreditPath AI

Loan default risk scoring: a LightGBM pipeline behind a FastAPI endpoint, with a React form UI.
The API turns default probability into expected loss and a recovery plan.

## Layout
| Path | What it is |
|---|---|
| `app.py` | FastAPI app: `GET /health`, `POST /risk-score`, serves `static/` (built UI) if present |
| `recommendation_engine.py` | Loads the model; expected loss and recovery-tier rules |
| `models/` | Trained pipeline artifact ([notes](models/CLAUDE.md)) |
| `creditpath-ui/` | React + Vite frontend ([notes](creditpath-ui/CLAUDE.md)) |
| `notebooks/` | Preprocessing, EDA, training ([notes](notebooks/CLAUDE.md)) |
| `data/`, `database/` | Raw files and SQLite DB ([notes](data/CLAUDE.md)) |
| `deploy/`, `Dockerfile`, `.github/workflows/` | AWS deployment ([notes](deploy/CLAUDE.md)) |
| `setupdb.py` | Rebuilds the `loans` and `borrowers` tables from `data/*.txt` |

## Commands (from the repo root)
Use Python 3.11: the pinned model libraries are what the pickle loads with.
```
pip install -r requirements-api.txt -r requirements-test.txt
uvicorn app:app --reload          # API on :8000
pytest -q
cd creditpath-ui && npm ci && npm run dev   # UI on :5173, proxies to :8000
docker build -t creditpath-ai . && docker run -p 8000:8000 creditpath-ai
```
`requirements-api.txt` is the runtime set (in the image). `requirements.txt` is for notebooks.

## Things that are easy to get wrong
- `default_probability` is `1 - predict_proba[0][1]`: the model's class 1 means "Current".
- Allowed categories live in three places that must match the training data: `BorrowerInput`
  in `app.py`, the `<select>` options in `BorrowerForm.jsx`, and the fitted encoders.
- Adding or renaming a model feature means changing the model, `BorrowerInput`, the form and
  `tests/test_api.py` together.
- Recovery tiers cut at 50k / 200k / 500k expected loss, but the largest loan in the data is
  about 42k, so every realistic borrower is "Low". These are business rules: ask before changing.
- The UI shows expected loss with a rupee sign; the data's currency is not stated anywhere.
- The model was trained on SMOTE-balanced data, so treat probabilities as scores, not
  calibrated default rates.
- The API has no authentication.

## Environment variables
`MODEL_PATH`, `STATIC_DIR` (override default locations), `CORS_ORIGINS` (comma-separated; off by default).
