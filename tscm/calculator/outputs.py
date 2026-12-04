# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd


def restore_local_output(
    values: np.ndarray,
    sample_index: pd.Index | None,
    body_parts: pd.Index,
    *,
    name: str | None = None,
) -> pd.Series | pd.DataFrame:
    """Restore local results from an array of shape (N, P)."""
    if sample_index is None:
        return pd.Series(
            values[0],
            index=body_parts,
            name=name,
        )

    return pd.DataFrame(
        values,
        index=sample_index,
        columns=body_parts,
    )


def restore_overall_output(
    values: np.ndarray,
    sample_index: pd.Index | None,
    *,
    name: str | None = None,
) -> float | pd.Series:
    """Restore overall results from an array of shape (N, 1)."""
    if sample_index is None:
        return float(values[0, 0])

    return pd.Series(
        values[:, 0],
        index=sample_index,
        name=name,
    )