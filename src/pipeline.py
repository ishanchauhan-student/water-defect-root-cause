"""Module 3: preprocessing, dimensionality reduction and models (feature-list driven)."""
from functools import partial

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_CATEGORICAL_COLS = ["line_id", "shift"]


def safe_n_components(n_components: int, numeric_cols: list) -> int:
    """Cap k so SelectKBest/PCA never request more dims than exist."""
    return max(1, min(n_components, len(numeric_cols)))


def build_preprocessor(
    numeric_cols: list,
    categorical_cols: list = DEFAULT_CATEGORICAL_COLS,
) -> ColumnTransformer:
    """Impute + scale numerics; impute + one-hot encode categoricals."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, list(numeric_cols)),
        ("cat", cat_pipe, list(categorical_cols)),
    ])


def _dim_reducer(mode: str, n_components: int = 16, random_state: int = 42):
    if mode == "none":
        return "passthrough"
    if mode == "select_k":
        score = partial(mutual_info_classif, random_state=random_state)
        return SelectKBest(score_func=score, k=n_components)
    if mode == "pca":
        return PCA(n_components=n_components, random_state=random_state)
    raise ValueError(f"Unsupported dimensionality mode: {mode}")


def _lgbm(random_state: int) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=random_state,
        verbose=-1,
    )


def build_defect_detector(
    numeric_cols: list,
    categorical_cols: list = DEFAULT_CATEGORICAL_COLS,
    dim_mode: str = "select_k",
    n_components: int = 16,
    random_state: int = 42,
) -> Pipeline:
    """Stage A: binary defect detector."""
    return Pipeline([
        ("prep", build_preprocessor(numeric_cols, categorical_cols)),
        ("dim", _dim_reducer(dim_mode, safe_n_components(n_components, numeric_cols), random_state)),
        ("clf", _lgbm(random_state)),
    ])


def build_root_cause_classifier(
    numeric_cols: list,
    categorical_cols: list = DEFAULT_CATEGORICAL_COLS,
    random_state: int = 42,
) -> Pipeline:
    """Stage B: root-cause classifier trained on defect rows only (no dim step, keeps SHAP names)."""
    return Pipeline([
        ("prep", build_preprocessor(numeric_cols, categorical_cols)),
        ("clf", _lgbm(random_state)),
    ])
