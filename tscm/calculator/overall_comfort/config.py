# -*- coding: utf-8 -*-
from dataclasses import dataclass

@dataclass
class OverallComfortConfig:
    """
    Adjust configuration used to calculate overall comfort from local comfort.

    Attributes:
        is_transient (bool): Control whether to calculate transient comfort. Default is False.
        is_controlled (bool): Control whether to calculate controlled comfort. Default is False.
    """
    is_transient: bool = False
    is_controlled: bool = False