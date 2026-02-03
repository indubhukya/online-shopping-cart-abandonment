from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)


def train_classifier(
    X_train,
    y_train,
    class_weight: str | None = "balanced",
    use_smote: bool = False,
    random_state: int = 42,
):
    """
    Train a RandomForest classifier with optional SMOTE to combat imbalance.
    """
    X_resampled, y_resampled = X_train, y_train
    if use_smote and len(np.unique(y_train)) > 1:
        try:
            sampler = SMOTE(random_state=random_state)
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
        except ValueError:
            # Fall back to original data if SMOTE fails (e.g., too few minority samples)
            X_resampled, y_resampled = X_train, y_train

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=-1,
    )
    model.fit(X_resampled, y_resampled)
    return model


def evaluate_classifier(model, X_test, y_test):
    """
    Compute metrics suited for imbalanced data.
    Returns dictionary with scores and curves for plotting on the client.
    """
    probs = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "f1": f1_score(y_test, preds, zero_division=0),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "classification_report": classification_report(y_test, preds, zero_division=0),
    }

    # Prob-based metrics require both classes to be present in y_test
    if len(np.unique(y_test)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_test, probs)
        metrics["pr_auc"] = average_precision_score(y_test, probs)
        fpr, tpr, _ = roc_curve(y_test, probs)
        precision, recall, _ = precision_recall_curve(y_test, probs)
        metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        metrics["pr_curve"] = {"precision": precision.tolist(), "recall": recall.tolist()}
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
        metrics["roc_curve"] = None
        metrics["pr_curve"] = None

    return metrics


def run_clustering(X, n_clusters: int = 3, eps: float = 0.5, min_samples: int = 5):
    """
    Run KMeans and DBSCAN to discover patterns without labels.
    """
    km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42)
    km_labels = km.fit_predict(X)

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    db_labels = dbscan.fit_predict(X)

    inertia = float(km.inertia_)
    silhouette = None
    try:
        # Silhouette requires >1 cluster
        silhouette = float(silhouette_score(X, km_labels))
    except Exception:
        silhouette = None

    return {
        "kmeans": {
            "labels": km_labels.tolist(),
            "inertia": inertia,
            "silhouette": silhouette,
            "centers": km.cluster_centers_.tolist(),
        },
        "dbscan": {"labels": db_labels.tolist()},
    }
