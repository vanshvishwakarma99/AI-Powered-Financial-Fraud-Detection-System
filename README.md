# AI-Powered Financial Fraud Detection System

**Live demo:** [Open the app](https://ai-powered-financial-fraud-detection-system-bnue74qmgmwur4m2g6.streamlit.app/)

Flags suspicious financial transactions using a supervised classifier and an unsupervised anomaly detector, with a Streamlit web app and a REST API.

> The data is **synthetic**. This is a learning project, not a production system.

**Tech:** Python, scikit-learn, Pandas, SQL (SQLite), Streamlit, FastAPI, pytest

## Screenshots
| Approved | Blocked |
|---|---|
| ![Approved transaction](docs/screenshot_approve.png) | ![Blocked transaction](docs/screenshot_block.png) |

### Why it was flagged
![Score explanation and check history](docs/screenshot_explanation.png)

### Scoring a CSV file
![CSV upload results](docs/screenshot_upload.png)

## Features
- Check one transaction and see what raised its score
- Upload a CSV to score many transactions, filter and download the flagged ones
- Download the history of your checks
- REST API for single and batch scoring

## How it works
```
transactions -> SQL history features -> scaling and encoding -> classifier + Isolation Forest -> decision
```
| Decision | Meaning |
|---|---|
| APPROVE | Neither model flags the transaction |
| REVIEW | One model flags it |
| BLOCK | Both models flag it |

**History features** use only a customer's earlier transactions: past transaction count, amount compared with their past average, and transactions in the last 24 hours.

**Models**
- *Logistic Regression* learns from labelled examples. It was selected over Random Forest on validation PR-AUC (0.704 vs 0.699).
- *Isolation Forest* is fitted without labels and flags unusual behaviour.

The data is split by time (60% train, 20% validation, 20% test).

## Results on the test set
| Model | PR-AUC | Precision | Recall |
|---|---|---|---|
| Logistic Regression | 0.702 | 0.724 | 0.613 |
| Isolation Forest | 0.577 | 0.362 | 0.693 |

- **Precision:** how many flagged transactions were really fraud.
- **Recall:** how much of the fraud was caught.
- Accuracy is not used: only 1.5% of transactions are fraud, so approving everything would score about 98.5%.

## Run locally
Needs Python 3.12 or newer.
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```
Try the upload with `data/sample_transactions.csv`.

## API
```bash
uvicorn api:app --reload        # docs at http://127.0.0.1:8000/docs
```
| Method | Path | Purpose |
|---|---|---|
| POST | `/score` | Score one transaction |
| POST | `/score/batch` | Score 1 to 100 transactions |
| GET | `/health` | Service status |
| GET | `/model` | Classifier and thresholds |

## Tests and retraining
```bash
pytest -q
python -m screener.data         # regenerate the dataset
python -m screener.train        # retrain the models
```

## Project structure
| Path | Contents |
|---|---|
| `app.py` | Streamlit app |
| `api.py` | FastAPI service |
| `screener/` | Data generation, features, training, scoring |
| `notebooks/` | Analysis and charts |
| `data/` | Datasets and trained models |
| `tests/` | pytest tests |

## Limitations
- Scores on synthetic data do not predict real-world performance.
- CSV history features are calculated only from the uploaded file.
- The API expects the caller to supply history features.
- No authentication or monitoring.
