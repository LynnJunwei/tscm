# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from .constants import MEAN_SKIN_WEIGHTS


def calculate_mean_skin_temperature(
    local_skin_temperature: np.ndarray,
    body_parts: pd.Index,
    approach: int,
) -> np.ndarray:
    """Calculate mean skin temperature."""
    if approach not in MEAN_SKIN_WEIGHTS:
        raise ValueError("Mean skin temperature approach must be 3, 4, 7, or 8.")

    weights = np.zeros(len(body_parts), dtype=float)

    for region, region_weight in MEAN_SKIN_WEIGHTS[approach].items():
        mask = body_parts.str.endswith(region)
        count = int(mask.sum())
        if count == 0:
            raise ValueError(f"Missing region {region!r} required by the {approach}-site approach.")
        weights[mask] += region_weight / count

    return local_skin_temperature @ weights[:, None]