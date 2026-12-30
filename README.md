# AI-Powered Financial Fraud Detection System

Screens transactions using classification and anomaly detection, with a Streamlit app and a FastAPI endpoint.
The data is **synthetic**.

## Structure
```
.streamlit/   app settings
data/         dataset and trained model files
notebooks/    walkthrough notebook
screener/     data, SQL features, training, scoring
tests/        pytest tests
app.py        Streamlit app
api.py        FastAPI service
```

## Run locally (Python 3.12 or newer)
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

## Other commands
```bash
uvicorn api:app --reload        # API docs at http://127.0.0.1:8000/docs
pytest -q                       # tests
python -m screener.data         # regenerate the dataset
python -m screener.train        # retrain
```

## Results (test set, synthetic data)
| Model | PR-AUC | Precision | Recall |
|---|---|---|---|
| Logistic Regression | 0.702 | 0.724 | 0.613 |
| Isolation Forest | 0.577 | 0.362 | 0.693 |

These scores do not predict real-world performance.
