# -*- coding: utf-8 -*-
from numbers import Real
from typing import Literal
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype

from ..const import BODY_PARTS

def check_input_type(
    data,
    kind: Literal["local", "overall"],
    *,
    name: str,
) -> None:
    """Check the type of input data."""
    if kind not in ("local", "overall"):
        raise ValueError("kind must be 'local' or 'overall'.")

    if kind == "local":
        valid = isinstance(data, (pd.Series, pd.DataFrame))
        if not valid:
            raise TypeError(f"{name} must be a Series or DataFrame.")

    if kind == "overall":
        valid = isinstance(data, pd.Series) or (
            isinstance(data, Real)
            and not isinstance(data, (bool, np.bool_))
        )
        if not valid:
            raise TypeError(f"{name} must be a real scalar or Series.")


def check_sample_index(
    index: pd.Index,
    *,
    name: str,
) -> None:
    """Check if the sample index is unique."""
    if not index.is_unique:
        warnings.warn(
            f"{name} contains duplicate labels; "
            "samples will be paired by position.",
            UserWarning,
            stacklevel=2,
        )


def check_body_parts(
    parts: pd.Index,
    *,
    name: str,
) -> None:
    """Check if the body parts are valid."""
    if len(parts) < 2:
        raise ValueError(f"{name} must contain at least two body parts.")

    if not parts.is_unique:
        raise ValueError(f"Body parts for {name} must be unique.")

    unknown = parts[~parts.isin(BODY_PARTS)]
    if len(unknown):
        raise ValueError(f"{name} contains unknown body parts: {unknown.tolist()}")


def check_values(
    data,
    name: str,
    *,
    vmin: float | None,
    vmax: float | None,
) -> None:
    """Check if the values in the input data are valid."""
    if isinstance(data, (pd.Series, pd.DataFrame)):
        dtypes = [data.dtype] if isinstance(data, pd.Series) else data.dtypes
        if any(not (is_float_dtype(dt) or is_integer_dtype(dt)) for dt in dtypes):
            raise TypeError(f"{name} must have integer or floating-point dtype.")

        values = data.to_numpy(dtype=float, na_value=np.nan)

    elif isinstance(data, Real) and not isinstance(data, (bool, np.bool_)):
        values = np.asarray(data, dtype=float)

    else:
        raise TypeError(f"{name} must contain real numbers.")

    if not np.isfinite(values).all():
        raise ValueError(f"{name} must not contain missing values or infinity.")

    # Check vmin and vmax constraints
    if vmin is not None and vmax is not None and vmin > vmax:
        raise ValueError("vmin must not exceed vmax.")
    if vmin is not None and (values < vmin).any():
        raise ValueError(f"{name} must be greater than or equal to {vmin}.")
    if vmax is not None and (values > vmax).any():
        raise ValueError(f"{name} must be less than or equal to {vmax}.")


def prepare_local_input(
    data: pd.Series | pd.DataFrame,
    name: str,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[np.ndarray, pd.Index | None, pd.Index]:
    """
    Prepare local input data into a 2D array of shape (n_samples, n_parts).

    Args:
        data: A pandas Series or DataFrame containing the local input data.
        vmin: Optional minimum bound for clipping the data.
        vmax: Optional maximum bound for clipping the data.
        name: Name of the input data for error messages.
    Returns:
        tuple: A tuple containing the prepared data, the sample index, and the body parts.
    """
    check_input_type(data, "local", name=name)

    if isinstance(data, pd.Series):
        sample_index = None
        body_parts = data.index
    else:
        if len(data) == 0:
            raise ValueError(f"{name} must contain at least one sample.")
        sample_index = data.index
        body_parts = data.columns
        check_sample_index(sample_index, name=name)

    check_body_parts(body_parts, name=name)
    check_values(data, name=name, vmin=vmin, vmax=vmax)

    values = data.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if isinstance(data, pd.Series):
        values = values.reshape(1, -1)

    return values, sample_index, body_parts


def prepare_overall_input(
    data: float | pd.Series,
    name: str,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[np.ndarray, pd.Index | None]:
    """
    Prepare overall input data into a 2D array of shape (n_samples, 1).

    Args:
        data: A float or pandas Series containing the overall input data.
        vmin: Optional minimum bound for clipping the data.
        vmax: Optional maximum bound for clipping the data.
        name: Name of the input data for error messages.
    Returns:
        tuple: A tuple containing the prepared data and the sample index.
    """
    check_input_type(data, "overall", name=name)

    if isinstance(data, pd.Series):
        if len(data) == 0:
            raise ValueError(f"{name} must contain at least one sample.")
        sample_index = data.index
        check_sample_index(sample_index, name=name)
    else:
        sample_index = None

    check_values(data, name=name, vmin=vmin, vmax=vmax)

    if isinstance(data, pd.Series):
        values = data.to_numpy(dtype=float, na_value=np.nan, copy=True).reshape(-1, 1)
    else:
        values = np.array([[data]], dtype=float)

    return values, sample_index


def check_sample_match(*indexes: pd.Index | None) -> None:
    """Check sample counts and available sample indexes."""
    if len(indexes) < 2:
        raise ValueError("At least two inputs are required.")

    counts = [1 if index is None else len(index) for index in indexes]

    if any(count != counts[0] for count in counts[1:]):
        raise ValueError(f"Sample counts differ: {counts}.")

    available_indexes = [index for index in indexes if index is not None]
    if not available_indexes:
        return

    reference = available_indexes[0]
    if any(not reference.equals(index) for index in available_indexes[1:]):
        raise ValueError("Sample index values and order must match exactly.")


def check_body_match(*indexes: pd.Index) -> None:
    """Check body part labels and order across multiple inputs."""
    if len(indexes) < 2:
        raise ValueError("At least two inputs are required.")

    reference = indexes[0]
    if any(not reference.equals(index) for index in indexes[1:]):
        raise ValueError("Body part labels and order must match exactly.")