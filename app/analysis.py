from __future__ import annotations

import numpy as np
import pandas as pd


def summarize_clusters(X, labels, feature_names, top_n: int = 5):
    """
    Summarize clusters with counts and the most discriminative features.

    Uses variance of cluster means to surface features that differ the most
    across clusters, which aids interpretation for behavioural mining.
    """
    labels = np.asarray(labels)
    df = pd.DataFrame(X, columns=feature_names)
    df["cluster"] = labels

    counts = df["cluster"].value_counts().sort_index().to_dict()
    means = df.groupby("cluster").mean(numeric_only=True)

    if means.empty:
        return {"counts": counts, "top_feature_means": {}}

    dispersion = means.var(axis=0).sort_values(ascending=False)
    top_features = dispersion.head(top_n).index.tolist()

    top_feature_means = {
        feature: {int(cluster): float(means.loc[cluster, feature]) for cluster in means.index}
        for feature in top_features
    }

    return {"counts": counts, "top_feature_means": top_feature_means}


def format_feature_importance(feature_names, importances, top_n: int = 15):
    """
    Pair feature names with importances and return the top_n sorted list.
    """
    paired = sorted(
        zip(feature_names, importances),
        key=lambda pair: pair[1],
        reverse=True,
    )
    top = paired[:top_n]
    return [{"feature": name, "importance": float(score)} for name, score in top]


def class_balance(y) -> dict[str, float]:
    """
    Report proportion of each class to help reason about imbalance.
    """
    if y is None:
        return {}
    counts = pd.Series(y).value_counts(normalize=True).to_dict()
    return {str(k): float(v) for k, v in counts.items()}
