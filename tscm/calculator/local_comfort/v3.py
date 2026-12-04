# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np

from ..inputs import prepare_local_input, prepare_overall_input, check_sample_match
from ..outputs import restore_local_output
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
        self.config = config or LocalComfortConfig()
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
        # prepare and validate input data
        local_sensation_arr, local_sensation_index, body_parts = prepare_local_input(
            local_sensation,
            name="local_sensation",
            vmin=-4,
            vmax=4
        )

        overall_sensation_arr, overall_sensation_index = prepare_overall_input(
            overall_sensation,
            name="overall_sensation",
            vmin=-4,
            vmax=4
        )

        # Check sample correspondence before array operations.
        check_sample_match(local_sensation_index, overall_sensation_index)
        local_comfort_index = local_sensation_index

        # Select coefficients for the specified body parts.
        coefficients = self._select_coefficients(body_parts)

        local_comfort_arr = self._calculate_array(
            s1=local_sensation_arr,
            s0=overall_sensation_arr,
            coefficients=coefficients,
            exponential=self.config.exponential,
        )

        return restore_local_output(
            values=local_comfort_arr,
            sample_index=local_comfort_index,
            body_parts=body_parts,
            name="Local Comfort"
        )


    def _select_coefficients(
        self,
        body_parts: pd.Index,
    ) -> dict[str, np.ndarray]:
        """Select this version's coefficients in input body-part order."""
        missing = body_parts[~body_parts.isin(self.coefficients.index)]
        if len(missing):
            raise ValueError(f"Missing local comfort coefficients for: {missing.tolist()}")

        selected = self.coefficients.loc[body_parts]
        return {
            name: selected[name].to_numpy(dtype=float)
            for name in selected.columns
        }


    @staticmethod
    def _calculate_array(
            s1: np.ndarray,
            s0: np.ndarray,
            coefficients: dict[str, np.ndarray],
            exponential: bool,
    ) -> np.ndarray:
        """
        Apply this version's formula to prepared inputs.

        Shapes:
            s1: (N, P)
            s0: (N, 1)
            each coefficient: (P,)
            output: (N, P)
        """
        c3 = np.where(s0 >= 0, coefficients["C32"], coefficients["C31"])
        c6 = coefficients["C6"]
        c7 = np.where(s0 >= 0, coefficients["C72"], coefficients["C71"])
        c8 = coefficients["C8"]
        n = coefficients["n"] if exponential else np.ones_like(coefficients["n"])

        s0_abs = np.abs(s0)
        max_comfort = c6 + c7 * s0_abs
        offset = c3 * s0_abs + c8

        signed_power = lambda x: np.sign(x) * np.power(np.abs(x), n)

        left_slope = (max_comfort + 4) / signed_power(-offset + 4)
        right_slope = (max_comfort + 4) / signed_power(-offset - 4)

        s1_offset = s1 + offset

        local_comfort = (
                (
                        (left_slope - right_slope)
                        / (np.exp(25 * s1_offset) + 1)
                        + right_slope
                )
                * signed_power(s1_offset)
                + max_comfort
        )

        return np.clip(local_comfort, -4, 4)