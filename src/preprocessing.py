from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_PREDICTORS, NUMERIC_PREDICTORS


def make_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    """Create preprocessing for the project's predictors.

    Set scale_numeric=True for linear regression and the MLP.
    Set scale_numeric=False for the Random Forest.
    """
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_PREDICTORS),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_PREDICTORS,
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )