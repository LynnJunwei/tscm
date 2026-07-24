# -*- coding: utf-8 -*-
import math

import pandas as pd
import numpy as np

from .constants import COEFFICIENT
from .config import LocalComfortConfig

class LocalComfortCalculator:
    """
    A class for calculating local comfort based on local sensation and overall sensation.
    """
    def __init__(self, config: LocalComfortConfig | None = None):
        """
        Args:
            config: Configuration of local comfort calculation. Refer to class LocalComfortConfig.
        """
        if config is None:
            config = LocalComfortConfig()
        self.config = config

    def calculate(self, local_sensation: pd.Series, overall_sensation: float) -> pd.Series:
        """
        Calculate the local comfort based on local sensation and overall sensation.

        Args:
            local_sensation: A series of local sensations.
            overall_sensation: A float of overall sensation.

        Returns:
            A series of local comfort.
        """
        body_parts = local_sensation.index
        local_comfort = pd.Series(index=body_parts)

        for body_part in body_parts:
            s1 = local_sensation[body_part]
            s0 = overall_sensation
            s0_abs = abs(s0)
            coefficients = COEFFICIENT[body_part]
            c31 = coefficients['C31']
            c32 = coefficients['C32']
            c6 = coefficients['C6']
            c71 = coefficients['C71']
            c72 = coefficients['C72']
            c8 = coefficients['C8']
            n = coefficients['n']
            if not self.config.exponential:
                n = 1

            c3 = c32 if s0 >= 0 else c31
            c7 = c72 if s0 >= 0 else c71

            max_comfort = c6 + c7 * s0_abs
            offset = c3 * s0_abs + c8
            left_slope = (max_comfort + 4) / ((-offset + 4) ** n)
            right_slope = (-max_comfort - 4) / ((offset + 4) ** n)
            s1_offset = s1 + offset
            local_comfort_i = (
                    (
                            (left_slope - right_slope) / (1 + math.exp(25 * s1_offset))
                            + right_slope
                    )
                    * (abs(s1_offset) ** n) * np.sign(s1_offset)
                    + max_comfort
            )

            local_comfort[body_part] = np.clip(local_comfort_i, -4, 4)

        return local_comfort