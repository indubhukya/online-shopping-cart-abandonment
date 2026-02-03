# Predictive Analysis of Online Shopping Cart Abandonment

Session-level behavioural mining system for explaining and predicting whether a shopping session ends in purchase or abandonment. The project favours classical, interpretable data mining over deep learning and explicitly focuses on pre-purchase behaviour (not post-purchase market basket analysis).

## Preloaded datasets (only these are used)
All analysis runs against one of the three bundled CSVs in `data/`:
1) `engagement_time_per_session.csv`
2) `purchase_or_no.csv`
3) `summary_table.csv`
Select one via the form or `dataset` field; uploads are disabled to keep experiments reproducible.

## Why session-level?
- Sessions capture real-time intent, hesitations, and friction points that are lost in long-term user histories.
- Abandonment drivers change across sessions (device, latency, product mix), so per-session modelling yields higher temporal fidelity.
- Unlike market basket analysis, we study the journey *before* the basket is finalized, spotlighting dwell time, searches, retries, and checkout attempts.

## Dataset assumptions
- Input: CSV where each row = one session.
- Mixed numerical + categorical columns; optional binary target `1=purchase`, `0=abandonment` (present in `purchase_or_no.csv`).
- Dataset may be imbalanced; models remain robust with class weights and optional SMOTE.

## Feature engineering (implemented in `app/preprocess.py`)
- **Engagement & intensity:** total/unique events, engagement time, session duration.
- **Funnel progression:** add-to-cart count, checkout-start flag, purchase count, cart→purchase time.
- **Temporal:** hour of day, day of week, weekend indicator.
- **Navigation & friction:** page views, product views, search usage, repeated views.
- **Contextual:** device type, browser/OS, country (if present).
- Defensive logic derives features only when source columns exist, keeping arbitrary session CSVs compatible.

## Pipeline
1) **Preprocessing**: drop duplicates; engineer session features; impute missing values; scale numerics; one-hot encode categoricals; train/test split helper.
2) **Unsupervised discovery**: KMeans (with inertia + silhouette) and DBSCAN; `app/analysis.py` summarizes clusters by counts and top differentiating features.
3) **Supervised prediction**: RandomForest with class weights and optional SMOTE; feature importance is returned for interpretability.
4) **Evaluation metrics**: precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, classification report (all imbalance-aware).

## FastAPI service
- Landing page at `/` provides an HTML form to choose a preloaded dataset and run the pipeline.
- `POST /analyze` accepts `dataset` (one of the names above), optional `target`, `use_smote` (`true`/`false`), and `k` (KMeans clusters).
- Response JSON: dataset name, shape, clustering labels/quality, cluster summaries, metrics, class balance, and feature importance.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Open http://localhost:8000 and pick one of the datasets.

## Notes for experiments
- Keep the target binary; otherwise only clustering will run (e.g., `purchase_or_no.csv` includes `target`).
- For highly imbalanced targets, enable SMOTE; metrics include PR-AUC to reflect minority-class performance.
- Feature names align with engineered columns so importances map cleanly back to behaviour signals.
- Extend `engineer_session_features` to support site-specific logs (e.g., latency, coupon interactions) without touching the rest of the stack.
