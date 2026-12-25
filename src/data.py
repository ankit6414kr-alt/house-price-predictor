from typing import Tuple

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


def load_housing_data() -> Tuple[pd.DataFrame, pd.Series]:
    """Load California housing features and target values."""
    housing = fetch_california_housing(as_frame=True)
    return housing.data, housing.target


def split_housing_data(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create reproducible training and test subsets."""
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )

