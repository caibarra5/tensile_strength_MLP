import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


RANDOM_SEED = 42


def make_grouped_splits(
    groups,
    test_fraction=0.15,
    validation_fraction=0.15,
    random_state=RANDOM_SEED,
):
    """Return row positions for train, validation, and test sets.

    Fractions apply approximately to the number of unique groups, not rows.
    Each group, such as a test_series_id, stays entirely within one split.
    """
    groups = np.asarray(groups)

    if groups.ndim != 1:
        raise ValueError("groups must be a one-dimensional sequence.")
    if pd.isna(groups).any():
        raise ValueError("Group labels contain missing values.")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if test_fraction + validation_fraction >= 1:
        raise ValueError("Test and validation fractions must sum to less than 1.")
    if len(np.unique(groups)) < 3:
        raise ValueError("At least three distinct groups are needed for three splits.")

    row_positions = np.arange(len(groups)).reshape(-1, 1)

    # Set aside test groups.
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=test_fraction,
        random_state=random_state,
    )
    train_validation_idx, test_idx = next(
        first_split.split(row_positions, groups=groups)
    )

    # Split validation groups from the remaining groups.
    validation_relative_fraction = validation_fraction / (1 - test_fraction)
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_relative_fraction,
        random_state=random_state + 1,
    )
    train_relative_idx, validation_relative_idx = next(
        second_split.split(
            row_positions[train_validation_idx],
            groups=groups[train_validation_idx],
        )
    )

    train_idx = train_validation_idx[train_relative_idx]
    validation_idx = train_validation_idx[validation_relative_idx]

    return {
        "train": train_idx,
        "validation": validation_idx,
        "test": test_idx,
    }