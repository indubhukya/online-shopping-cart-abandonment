from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# -----------------------------------------------------------------------------
# Feature engineering helpers
# -----------------------------------------------------------------------------


def _first_present(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    """Return the first column name that exists in the dataframe."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _safe_datetime(series: pd.Series) -> pd.Series:
    """Parse datetimes; coerce errors to NaT so computations stay robust."""
    return pd.to_datetime(series, errors="coerce", utc=True)


def engineer_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build interpretable, session-level behavioural features.

    The function is defensive: it only derives a feature when the needed source
    columns exist, so arbitrary session CSVs remain compatible.
    """
    df = df.copy()

    # Engagement & intensity ----------------------------------------------------
    event_col = _first_present(df, ["event_sequence", "events", "raw_events"])
    if event_col:
        df["engagement_total_events"] = df[event_col].fillna("").apply(
            lambda s: len(str(s).split("|")) if isinstance(s, (str, bytes)) else 0
        )
        df["engagement_unique_event_types"] = df[event_col].fillna("").apply(
            lambda s: len(set(str(s).split("|"))) if isinstance(s, (str, bytes)) else 0
        )

    count_col = _first_present(df, ["event_count", "total_events", "num_events"])
    if count_col and "engagement_total_events" not in df.columns:
        df["engagement_total_events"] = pd.to_numeric(df[count_col], errors="coerce")

    eng_time_col = _first_present(df, ["engagement_time", "time_on_site_sec", "active_seconds"])
    if eng_time_col:
        df["engagement_time_seconds"] = pd.to_numeric(df[eng_time_col], errors="coerce")

    # Session duration ----------------------------------------------------------
    start_col = _first_present(df, ["session_start", "start_time", "start_ts"])
    end_col = _first_present(df, ["session_end", "end_time", "end_ts"])
    if start_col and end_col:
        start = _safe_datetime(df[start_col])
        end = _safe_datetime(df[end_col])
        df["session_duration_seconds"] = (end - start).dt.total_seconds()

    # Funnel progression --------------------------------------------------------
    add_to_cart_col = _first_present(df, ["add_to_cart", "cart_additions", "add_to_cart_count"])
    if add_to_cart_col:
        df["funnel_add_to_cart_count"] = pd.to_numeric(df[add_to_cart_col], errors="coerce")

    checkout_col = _first_present(df, ["checkout_started", "checkout_flag", "began_checkout"])
    if checkout_col:
        df["funnel_checkout_started"] = (
            pd.to_numeric(df[checkout_col], errors="coerce").fillna(0).astype(int)
        )

    purchase_col = _first_present(df, ["purchase_count", "orders", "purchases"])
    if purchase_col:
        df["funnel_purchase_count"] = pd.to_numeric(df[purchase_col], errors="coerce")

    cart_time_col = _first_present(df, ["cart_time", "add_to_cart_time"])
    purchase_time_col = _first_present(df, ["purchase_time", "order_time"])
    if cart_time_col and purchase_time_col:
        cart_ts = _safe_datetime(df[cart_time_col])
        purchase_ts = _safe_datetime(df[purchase_time_col])
        df["funnel_cart_to_purchase_seconds"] = (purchase_ts - cart_ts).dt.total_seconds()

    # Temporal ------------------------------------------------------------------
    ts_col = start_col or _first_present(df, ["timestamp", "first_event_time"])
    if ts_col:
        ts = _safe_datetime(df[ts_col])
        df["temporal_hour_of_day"] = ts.dt.hour
        df["temporal_day_of_week"] = ts.dt.dayofweek
        df["temporal_is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(int)

    # Navigation & friction -----------------------------------------------------
    page_views_col = _first_present(df, ["page_views", "pages_viewed", "views"])
    if page_views_col:
        df["nav_page_views"] = pd.to_numeric(df[page_views_col], errors="coerce")

    product_views_col = _first_present(df, ["product_views", "products_viewed"])
    if product_views_col:
        df["nav_product_views"] = pd.to_numeric(df[product_views_col], errors="coerce")

    search_col = _first_present(df, ["search_count", "search_queries", "searches"])
    if search_col:
        df["nav_search_usage"] = pd.to_numeric(df[search_col], errors="coerce")

    repeat_view_col = _first_present(df, ["repeat_product_views", "revisit_count"])
    if repeat_view_col:
        df["nav_repeated_views"] = pd.to_numeric(df[repeat_view_col], errors="coerce")

    # Contextual (device, browser, country) are preserved as provided.
    return df


# -----------------------------------------------------------------------------
# Preprocessing
# -----------------------------------------------------------------------------


def split_features_target(df: pd.DataFrame, target: str | None = None):
    """
    Split dataframe into (X, y). If target is None or missing, return (df, None).
    """
    if target and target in df.columns:
        y = df[target]
        X = df.drop(columns=[target])
    else:
        X = df
        y = None
    return X, y


def build_preprocess_pipeline(X: pd.DataFrame) -> ColumnTransformer:
    """
    Create a preprocessing pipeline:
    - impute missing numerics with median
    - impute missing categoricals with most-frequent
    - one-hot encode categoricals
    - scale numerics
    """
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return preprocessor


def preprocess_dataframe(df: pd.DataFrame, target: str | None = None):
    """
    Clean and transform a dataframe.
    Returns: (X_processed ndarray, y Series | None, fitted_preprocessor, feature_names)
    """
    df = df.copy()
    df = df.drop_duplicates()
    df = engineer_session_features(df)
    X, y = split_features_target(df, target)

    preprocessor = build_preprocess_pipeline(X)
    X_processed = preprocessor.fit_transform(X)

    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    feature_names: list[str] = []
    if numeric_cols:
        feature_names.extend(numeric_cols)
    if categorical_cols:
        encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        encoded_names = encoder.get_feature_names_out(categorical_cols).tolist()
        feature_names.extend(encoded_names)

    return X_processed, y, preprocessor, feature_names


def make_train_test(
    X_processed, y, test_size: float = 0.2, random_state: int = 42, stratify: bool = True
):
    if y is None:
        return None
    strat = y if stratify else None
    return train_test_split(
        X_processed, y, test_size=test_size, random_state=random_state, stratify=strat
    )
