# -*- coding: utf-8 -*-
from dataclasses import dataclass

@dataclass
class LocalComfortConfig:
    """
    Adjust configuration used to calculate local comfort from local sensation and overall sensation.

    Attributes:
        exponential (bool): Control whether to use exponential function to calculate local comfort.
            Default is True. If set to False, n for all body parts will be set to 1.
    """
    exponential: bool = True
