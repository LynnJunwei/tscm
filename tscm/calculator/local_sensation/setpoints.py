# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from numbers import Real
from pathlib import Path

from .config import SetpointConfig
from .constants import MEAN_SKIN_WEIGHTS


DATA_DIR = Path(__file__).resolve().parent / "data"


def get_setpoint_profile(config: SetpointConfig) -> pd.DataFrame:
    if config.source == "fixed_ucb":
        return get_fixed_ucb_setpoints(**config.parameters)

    if config.source == "adaptive_ucb":
        return get_adaptive_ucb_setpoints(**config.parameters)

    if config.source == "adaptive_null_zone":
        return get_adaptive_null_zone_setpoints(**config.parameters)

    raise ValueError(f"Unsupported setpoint source: {config.source!r}.")


def _read_setpoint_data(filename: str, columns: list[str]) -> pd.DataFrame:
    """Read a setpoint table and check its columns."""
    table = pd.read_csv(DATA_DIR / filename)

    if table.columns.tolist() != columns:
        raise ValueError(f"{filename} must contain columns: {columns}.")
    if table.empty:
        raise ValueError(f"{filename} contains no setpoint data.")

    return table


def get_fixed_ucb_setpoints() -> pd.DataFrame:
    table = _read_setpoint_data(
        "fixed_ucb.csv",
        ["body_part", "neutral"],
    ).set_index("body_part")

    table["lower"] = table["neutral"]
    table["upper"] = table["neutral"]

    profile = table[["lower", "neutral", "upper"]]
    return profile


def get_adaptive_ucb_setpoints(*, clothing: str, met: float) -> pd.DataFrame:
    if not isinstance(clothing, str):
        raise TypeError("clothing must be a string.")

    if clothing not in ("Summer", "WinterIndoor"):
        raise ValueError("clothing must be 'Summer' or 'WinterIndoor'.")

    if isinstance(met, (bool, np.bool_)) or not isinstance(met, Real):
        raise TypeError("met must be a real number.")
    if not np.isfinite(met) or met <= 0:
        raise ValueError("met must be finite and greater than 0.")

    # An exact boundary belongs to the higher metabolic-rate group.
    boundaries = [0.9, 1.05, 1.15, 1.25]
    met_levels = [0.8, 1.0, 1.1, 1.2, 1.3]

    met_index = np.searchsorted(boundaries, met, side="right")
    selected_met = met_levels[met_index]

    table = _read_setpoint_data(
        "adaptive_ucb.csv",
        ["clothing", "met", "body_part", "lower", "neutral", "upper"],
    )

    selected = table.loc[
        (table["clothing"] == clothing) & (table["met"] == selected_met)
    ]
    profile = selected.set_index("body_part")[["lower", "neutral", "upper"]]
    return profile


def get_adaptive_null_zone_setpoints(*, sex: str,) -> pd.DataFrame:
    if not isinstance(sex, str):
        raise TypeError("sex must be a string.")

    if sex not in ("male", "female"):
        raise ValueError("sex must be 'male' or 'female'.")

    table = _read_setpoint_data(
        "adaptive_null_zone.csv",
        ["sex", "body_part", "lower", "neutral", "upper"],
    )

    selected = table.loc[table["sex"] == sex]
    profile = selected.set_index("body_part")[["lower", "neutral", "upper"]]
    return profile


def prepare_setpoints(
    profile: pd.DataFrame,
    *,
    body_parts: pd.Index,
    approach: int,
) -> dict[str, np.ndarray | float]:
    """Prepare one reference profile shared by all samples in a batch.

    Args:
        profile: Full reference table with lower, neutral and upper columns.
        body_parts: Validated input body parts, in calculation order.
        approach: Mean skin-temperature method: 3, 4, 7 or 8.

    Returns:
        Local reference arrays with shape (P,), and scalar mean bounds.
    """

    if approach not in MEAN_SKIN_WEIGHTS:
        raise ValueError(
            "Mean skin temperature approach must be 3, 4, 7, or 8."
        )

    missing = body_parts[~body_parts.isin(profile.index)]
    if len(missing):
        raise ValueError(
            f"Missing setpoints for: {missing.tolist()}."
        )

    # Calculate reference means from the full profile before selecting parts.
    mean_bounds = np.zeros(2, dtype=float)

    for region, weight in MEAN_SKIN_WEIGHTS[approach].items():
        mask = profile.index.str.endswith(region)

        if not mask.any():
            raise ValueError(
                f"Setpoint profile is missing region {region!r} "
                f"required by the {approach}-site approach."
            )

        region_values = profile.loc[
            mask, ["lower", "upper"]
        ].to_numpy(dtype=float)

        mean_bounds += region_values.mean(axis=0) * weight

    selected = profile.loc[body_parts]

    return {
        "lower": selected["lower"].to_numpy(dtype=float, copy=True),
        "neutral": selected["neutral"].to_numpy(dtype=float, copy=True),
        "upper": selected["upper"].to_numpy(dtype=float, copy=True),
        "mean_lower": float(mean_bounds[0]),
        "mean_upper": float(mean_bounds[1]),
    }