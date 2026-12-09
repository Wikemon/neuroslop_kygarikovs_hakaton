"""Предобработка признаков и два взвешенных L2-прогноза одного компонента."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def clean_numbers(frame):
    return frame.astype(float).replace([np.inf, -np.inf], np.nan)


def clean_categories(frame):
    strings = frame.astype("string")
    return strings.astype(object).where(strings.notna(), np.nan)


numeric_pipeline = make_pipeline(
    FunctionTransformer(clean_numbers, feature_names_out="one-to-one"),
    SimpleImputer(strategy="median"),
    StandardScaler(),
)
categorical_pipeline = make_pipeline(
    FunctionTransformer(clean_categories, feature_names_out="one-to-one"),
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"),
)
preprocessor = ColumnTransformer(
    [
        ("numeric", numeric_pipeline, make_column_selector(dtype_include=["number", "bool"])),
        (
            "categorical",
            categorical_pipeline,
            make_column_selector(dtype_exclude=["number", "bool"]),
        ),
    ]
)


weak_names = {
    "price",
    "current_price",
    "photos_count",
    "description_length",
    "description_missing",
    "base_title",
    "title",
    "region",
    "published_at",
    "closed_at",
    "product_median_price",
    "relative_price",
    "relative_current_price",
    "log_relative_price",
    "log_price",
    "is_overpriced",
    "median_description_length",
    "relative_description_length",
}
weak_prefix = (
    "region_type_",
    "category_type_",
    "seller_type_",
    "seller_previous_",
    "seller_block",
    "seller_expired",
    "seasonal_",
    "is_used",
    "is_new",
    "is_like_new",
    "is_negotiable",
    "is_urgent",
    "is_excellent",
    "is_good_condition",
    "has_documents",
    "has_package",
)


def make_group_estimator(frame, C, context_columns):
    weak_cols = [
        c for c in frame if c in weak_names or c.startswith(weak_prefix) or c in context_columns
    ]
    strong_cols = [c for c in frame if c not in weak_cols]
    transformers = []
    weights = {}
    for group, cols in [("weak", weak_cols), ("strong", strong_cols)]:
        for kind, pipe, sel in [
            ("num", numeric_pipeline, make_column_selector(dtype_include=["number", "bool"])),
            ("cat", categorical_pipeline, make_column_selector(dtype_exclude=["number", "bool"])),
        ]:
            selected = sel(frame[cols])
            name = group + "_" + kind
            if selected:
                transformers.append((name, clone(pipe), selected))
                weights[name] = 0.35 if group == "weak" else 1.0
    return make_pipeline(
        ColumnTransformer(transformers, transformer_weights=weights),
        LogisticRegression(C=C, max_iter=2000),
    )


def component_probability(frame, component, target, pseudo, ids, context_columns):
    """Взвешиваем прогноз на verified и прогноз с дополнительными метками."""
    gold = target.to_frame().assign(weight=1.0)
    labels = pd.concat([gold, pseudo])
    probabilities = []
    for rows, c in [(gold, 1.0), (labels, 0.3)]:
        if component == "baseline":
            estimator = make_pipeline(clone(preprocessor), LogisticRegression(C=c, max_iter=2000))
        else:
            estimator = make_group_estimator(frame, c, context_columns)
        estimator.fit(
            frame.loc[rows.index], rows.is_deal, logisticregression__sample_weight=rows.weight
        )
        probabilities.append(estimator.predict_proba(frame.loc[ids])[:, 1])
    return 0.25 * probabilities[0] + 0.75 * probabilities[1]
