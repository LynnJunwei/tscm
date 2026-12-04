# -*- coding: utf-8 -*-
from .config import LocalComfortConfig
from .v1 import LocalComfortCalculator as LocalComfortCalculatorV1
from .v2 import LocalComfortCalculator as LocalComfortCalculatorV2
from .v3 import LocalComfortCalculator as LocalComfortCalculatorV3

LOCAL_COMFORT_CALCULATORS = {
    'v1': LocalComfortCalculatorV1,
    'v2': LocalComfortCalculatorV2,
    'v3': LocalComfortCalculatorV3,
}