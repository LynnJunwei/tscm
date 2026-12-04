# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class SetpointConfig:
    """
    Configure the source of skin-temperature setpoints.

    Attributes:
        source: Setpoint source.
            "fixed_ucb": Fixed UCB setpoints; no parameters.
            "adaptive_ucb": UCB setpoints selected by clothing and met.
            "adaptive_null_zone": Neutral-zone bounds selected by sex.
        parameters: Arguments passed to the selected source function.
    """
    source: Literal[
        "fixed_ucb",
        "adaptive_ucb",
        "adaptive_null_zone"
    ]
    parameters: dict = field(default_factory=dict)


@dataclass
class LocalSensationConfig:
    """
    Configure local sensation calculation.

    Attributes:
        dynamic: Whether to include the dynamic component. Default is False.
        mean_skin_temperature_approach: Number of sites used to calculate mean skin temperature: 3, 4, 7, or 8.
            Default is 7.
        setpoint: Setpoint source and its parameters. Defaults to fixed UCB setpoints.
    """
    dynamic: bool = False
    mean_skin_temperature_approach: Literal[3, 4, 7, 8] = 7
    setpoint: SetpointConfig = field(
        default_factory=lambda: SetpointConfig(source="fixed_ucb")
    )