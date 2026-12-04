# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np

from ..inputs import prepare_local_input
from ..outputs import restore_overall_output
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
        local_comfort_arr, local_comfort_index, body_parts = prepare_local_input(
            local_comfort,
            name="local_comfort",
            vmin=-4,
            vmax=4
        )

        overall_comfort_index = local_comfort_index

        overall_comfort_arr = self._calculate_array(
            local_comfort=local_comfort_arr,
            body_parts=body_parts.to_numpy(dtype=str),
            is_transient=self.config.is_transient,
            is_controlled=self.config.is_controlled,
        )

        return restore_overall_output(
            values=overall_comfort_arr,
            sample_index=overall_comfort_index,
            name="Overall Comfort",
        )


    @staticmethod
    def _calculate_array(
            local_comfort: np.ndarray,
            body_parts: np.ndarray,
            is_transient: bool,
            is_controlled: bool,
    ) -> np.ndarray:
        """
        Calculate using validated inputs.

        Shapes:
            local_comfort: (N, P)
            body_parts: (P,)
            output: (N, 1)
        """
        # Sort once and retain the corresponding body-part positions.
        order = np.argsort(local_comfort, axis=1)
        sorted_comfort = np.take_along_axis(local_comfort, order, axis=1)

        # Identify hands and feet using explicit body-part names.
        is_hand = np.isin(body_parts, ["LHand", "RHand"])
        is_foot = np.isin(body_parts, ["LFoot", "RFoot"])

        lowest_two = order[:, :2]

        # Use the third-lowest value when the two lowest are both hands or both feet.
        use_third = (
                is_hand[lowest_two].all(axis=1)
                | is_foot[lowest_two].all(axis=1)
        )

        lowest = sorted_comfort[:, 0]
        second_lowest = sorted_comfort[:, 1].copy()

        if use_third.any():
            if local_comfort.shape[1] < 3:
                raise ValueError(
                    "At least three body parts are required when the "
                    "two lowest comfort values come from both hands "
                    "or both feet."
                )

            second_lowest[use_third] = sorted_comfort[use_third, 2]

        if is_transient or is_controlled:
            highest = sorted_comfort[:, -1]
            overall_comfort = (lowest + second_lowest + highest) / 3
        else:
            overall_comfort = (lowest + second_lowest) / 2

        return overall_comfort.reshape(-1, 1)
