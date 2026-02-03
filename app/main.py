from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from .analysis import class_balance, format_feature_importance, summarize_clusters
from .models import evaluate_classifier, run_clustering, train_classifier
from .preprocess import make_train_test, preprocess_dataframe

DATASETS = {
    "engagement_time_per_session": Path("data/engagement_time_per_session.csv"),
    "purchase_or_no": Path("data/purchase_or_no.csv"),
    "summary_table": Path("data/summary_table.csv"),
}

app = FastAPI(
    title="Predictive Analysis of Online Shopping Cart Abandonment",
    description=(
        "Session-level behavioural mining to explain and predict purchase vs abandonment "
        "without deep learning assumptions."
    ),
    version="0.2.0",
)


def _options_html() -> str:
    return "".join(f'<option value="{name}">{name}</option>' for name in DATASETS.keys())


@app.get("/", response_class=HTMLResponse)
def home():
    return f"""
    <html>
      <head>
        <title>Predictive Analysis of Online Shopping Cart Abandonment</title>
        <style>
          body {{ font-family: Arial, sans-serif; max-width: 820px; margin: 32px auto; line-height: 1.5; }}
          h1 {{ margin-bottom: 0; }}
          p.desc {{ color: #444; margin-top: 4px; }}
          form {{ margin-top: 24px; padding: 16px; border: 1px solid #ddd; border-radius: 8px; }}
          label {{ display: block; margin-top: 12px; font-weight: 600; }}
          input, select {{ margin-top: 4px; padding: 6px; width: 100%; }}
          button {{ margin-top: 16px; padding: 10px 14px; background: #111; color: #fff; border: none; border-radius: 6px; cursor: pointer; }}
          code {{ background: #f5f5f5; padding: 2px 5px; border-radius: 4px; }}
        </style>
      </head>
      <body>
        <h1>Predictive Analysis of Online Shopping Cart Abandonment</h1>
        <p class="desc">
          Analyse one of the preloaded session-level datasets (no uploads) to engineer behavioural features,
          discover clusters, and predict purchase vs abandonment with imbalance-aware metrics.
        </p>
        <form action="/analyze" method="post">
          <label>Dataset (preloaded)</label>
          <select name="dataset" required>{_options_html()}</select>

          <label>Target column (optional for clustering)</label>
          <input name="target" type="text" placeholder="e.g., target" />

          <label>Use SMOTE for oversampling? (classification)</label>
          <select name="use_smote">
            <option value="false" selected>No</option>
            <option value="true">Yes</option>
          </select>

          <label>Clusters (KMeans)</label>
          <input name="k" type="number" value="3" min="2" max="10" />

          <button type="submit">Run analysis</button>
        </form>
        <p>API: <code>POST /analyze</code> with form fields: dataset (name), target, use_smote (true/false), k (int).</p>
      </body>
    </html>
    """


@app.get("/datasets")
def list_datasets():
    return {name: str(path) for name, path in DATASETS.items()}


@app.post("/analyze")
async def analyze(
    dataset: str = Form(...),
    target: Optional[str] = Form(default=None),
    use_smote: str = Form(default="false"),
    k: int = Form(default=3),
):
    path = DATASETS.get(dataset)
    if not path:
        raise HTTPException(status_code=400, detail="Dataset not recognized. Choose one of the predefined names.")
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Dataset file missing on server: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise HTTPException(status_code=400, detail=f"Dataset {dataset} is empty.")

    X_processed, y, _preprocessor, feature_names = preprocess_dataframe(df, target=target)

    clustering = run_clustering(X_processed, n_clusters=k)
    cluster_summary = summarize_clusters(
        X_processed,
        clustering["kmeans"]["labels"],
        feature_names,
        top_n=7,
    )

    classification_result = None
    if y is not None:
        if len(pd.Series(y).unique()) < 2:
            classification_result = {"message": "Need at least two classes in target column."}
        else:
            split = make_train_test(X_processed, y)
            if split is None:
                classification_result = {"message": "Not enough label information for classification."}
            else:
                X_train, X_test, y_train, y_test = split
                clf = train_classifier(X_train, y_train, use_smote=use_smote.lower() == "true")
                metrics = evaluate_classifier(clf, X_test, y_test)
                classification_result = {
                    "metrics": metrics,
                    "class_balance": class_balance(y),
                    "feature_importances": format_feature_importance(
                        feature_names, clf.feature_importances_.tolist()
                    ),
                    "feature_names": feature_names,
                }

    payload = {
        "dataset": dataset,
        "rows": len(df),
        "columns": list(df.columns),
        "clustering": clustering,
        "cluster_summary": cluster_summary,
        "classification": classification_result,
    }
    return JSONResponse(payload)


@app.get("/health")
def health():
    return {"status": "ok"}
