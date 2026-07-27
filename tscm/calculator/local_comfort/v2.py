# -*- coding: utf-8 -*-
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
        self.coefficients = pd.DataFrame(COEFFICIENT).T

    def calculate(
            self,
            local_sensation: pd.Series | pd.DataFrame,
            overall_sensation: float | pd.Series
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the local comfort based on local sensation and overall sensation.

        Args:
            local_sensation: A Series or DataFrame of local sensations.
            overall_sensation: A float or Series of overall sensations.

        Returns:
            A Series or DataFrame of local comfort.
        """
        # process input local sensations
        if isinstance(local_sensation, pd.Series):
            body_parts = local_sensation.index
            local_sensation_arr = local_sensation.to_numpy(dtype=float).reshape(1, -1)
            is_local_sensation_series = True
        elif isinstance(local_sensation, pd.DataFrame):
            body_parts = local_sensation.columns
            local_sensation_arr = local_sensation.to_numpy(dtype=float)
            is_local_sensation_series = False
        else:
            raise ValueError("Input local sensations must be a Series or DataFrame.")

        # process input overall sensations
        if np.isscalar(overall_sensation):
            overall_sensation_arr = np.full((len(local_sensation), 1), float(overall_sensation)).reshape(-1, 1)
        elif isinstance(overall_sensation, pd.Series):
            if  len(overall_sensation) != len(local_sensation):
                raise ValueError("Overall sensation length does not match number of samples.")
            overall_sensation_arr = overall_sensation.to_numpy(dtype=float).reshape(-1, 1)
        else:
            raise ValueError("Input overall sensation must be a float or Series.")

        # process coefficients
        coefficients = self.coefficients.reindex(body_parts)
        if coefficients.isnull().values.any():
            raise ValueError("Input local sensations from unknown body parts.")

        # prepare parameters for calculation
        s1 = local_sensation_arr
        s0 = overall_sensation_arr
        s0_abs = np.abs(s0)

        C31 = coefficients['C31'].to_numpy()
        C32 = coefficients['C32'].to_numpy()
        C6 = coefficients['C6'].to_numpy()
        C71 = coefficients['C71'].to_numpy()
        C72 = coefficients['C72'].to_numpy()
        C8 = coefficients['C8'].to_numpy()
        n = coefficients['n'].to_numpy() if self.config.exponential else np.ones(len(body_parts))

        C3 = np.where(s0 >= 0, C32, C31)
        C7 = np.where(s0 >= 0, C72, C71)

        # calculation process
        max_comfort = C6 + C7 * s0_abs
        offset = C3 * s0_abs + C8
        left_slope = (max_comfort + 4) / np.power(-offset + 4, n)
        right_slope = (-max_comfort - 4) / np.power(offset + 4, n)
        s1_offset = s1 + offset

        local_comfort = (
                (
                        (left_slope - right_slope) / (1 + np.exp(25 * s1_offset))
                        + right_slope
                )
                * np.power(np.abs(s1_offset), n)
                * np.sign(s1_offset)
                + max_comfort
        )

        # return as DataFrame or Series
        local_comfort = pd.DataFrame(
            np.clip(local_comfort, -4, 4),
            index=local_sensation.index,
            columns=body_parts,
        )

        return local_comfort.iloc[0] if is_local_sensation_series else local_comfort