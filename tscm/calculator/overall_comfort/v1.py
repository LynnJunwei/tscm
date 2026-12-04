# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np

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
        if config is None:
            config = OverallComfortConfig()
        self.config = config

    def calculate(self, local_comfort: pd.Series) -> float:
        """
        Calculate the overall comfort based on local comfort.

        Args:
            local_comfort: A Series of local comfort.

        Returns:
            A float or Series of overall comfort.
        """

        local_comfort_sorted = local_comfort.sort_values(ascending=True)

        lowest_comfort = local_comfort_sorted.iloc[0]
        second_lowest_comfort = local_comfort_sorted.iloc[1]

        if self._are_hands_feet_lowest(local_comfort_sorted):
            second_lowest_comfort = local_comfort_sorted.iloc[2]

        if self.config.is_controlled or self.config.is_transient:
            highest_comfort = local_comfort_sorted.iloc[-1]
            overall_comfort = (lowest_comfort + second_lowest_comfort + highest_comfort) / 3
        else:
            overall_comfort = (lowest_comfort + second_lowest_comfort) / 2

        return float(overall_comfort)

    @ staticmethod
    def _are_hands_feet_lowest(local_comfort_sorted) -> bool:
        """
        Determine if the most extreme comfort in a given sorted comfort series are from the hands or feet.
        """
        body_parts_sorted = local_comfort_sorted.index
        are_hands_lowest = body_parts_sorted[0].endswith("Hand") and body_parts_sorted[1].endswith("Hand")
        are_feet_lowest = body_parts_sorted[0].endswith("Foot") and body_parts_sorted[1].endswith("Foot")
        return are_hands_lowest or are_feet_lowest