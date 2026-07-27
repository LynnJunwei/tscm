# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from typing_extensions import override

from .config import OverallComfortConfig

class OverallComfortCalculator:
    """
    A class for calculating overall comfort based on local comfort.
    """
    def __init__(self, config: OverallComfortConfig | None = None):
        """
        Args:
            config: Configuration of overall comfort calculation. Refer to class OverallComfortConfig.
        """
        self.config = config or OverallComfortConfig()

    def calculate(
            self,
            local_comfort: pd.Series | pd.DataFrame,
    ) -> float | pd.Series:
        """
        Calculate the overall comfort based on local comfort.

        Args:
            local_comfort: A Series or Dataframe of local comfort.

        Returns:
            A float or Series of overall comfort.
        """
        if isinstance(local_comfort, pd.Series):
            body_parts = local_comfort.index.to_numpy(dtype=str)
            local_comfort_arr = local_comfort.to_numpy(dtype=float).reshape(1, -1)
            is_local_comfort_series = True
        elif isinstance(local_comfort, pd.DataFrame):
            body_parts = local_comfort.columns.to_numpy(dtype=str)
            local_comfort_arr = local_comfort.to_numpy(dtype=float)
            is_local_comfort_series = False
        else:
            raise ValueError("Input local comfort must be a Series or DataFrame.")
        local_comfort_sorted = np.sort(local_comfort_arr, axis=1)
        body_parts_sorted = body_parts[np.argsort(local_comfort_arr, axis=1)]

        are_hands_lowest = np.char.endswith(body_parts_sorted[:, :2], "Hand")
        are_feet_lowest = np.char.endswith(body_parts_sorted[:, :2], "Foot")
        are_hands_feet_lowest = np.all(are_hands_lowest, axis=1) | np.all(are_feet_lowest, axis=1)

        second_lowest_comfort = np.where(
            are_hands_feet_lowest,
            local_comfort_sorted[:, 2],
            local_comfort_sorted[:, 1]
        )
        lowest_comfort = local_comfort_sorted[:, 0]

        if self.config.is_controlled or self.config.is_transient:
            highest_comfort = local_comfort_sorted[:, -1]
            overall_comfort = (lowest_comfort + second_lowest_comfort + highest_comfort) / 3
        else:
            overall_comfort = (lowest_comfort + second_lowest_comfort) / 2

        if is_local_comfort_series:
            return float(overall_comfort[0])

        return pd.Series(
            overall_comfort,
            index=local_comfort.index,
            name="overall_comfort"
        )
