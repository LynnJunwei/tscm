# -*- coding: utf-8 -*-

if __name__ == '__main__':
    from tscm.const import BODY_PARTS
    from tscm.calculator import LocalComfortConfig, Calculators
    import numpy as np
    import pandas as pd

    local_comfort_calculator = Calculators.local_comfort(version='v2')
    print(BODY_PARTS)

    np.random.seed(42)
    random_values = np.random.uniform(-4, 4, size=len(BODY_PARTS))
    local_sensation = pd.Series(random_values, index=BODY_PARTS)

    local_comfort = local_comfort_calculator.calculate(local_sensation=local_sensation, overall_sensation=2)
    print(local_comfort)

    overall_comfort_calculator = Calculators.overall_comfort(version='v1')
    overall_comfort = overall_comfort_calculator.calculate(local_comfort=local_comfort)
    print(overall_comfort)