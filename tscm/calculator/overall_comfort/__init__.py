# -*- coding: utf-8 -*-
from .config import OverallComfortConfig
from .v1 import OverallComfortCalculator as OverallComfortCalculatorV1
from .v2 import OverallComfortCalculator as OverallComfortCalculatorV2
from .v3 import OverallComfortCalculator as OverallComfortCalculatorV3

OVERALL_COMFORT_CALCULATORS = {
    'v1': OverallComfortCalculatorV1,
    'v2': OverallComfortCalculatorV2,
    'v3': OverallComfortCalculatorV3,
}