# -*- coding: utf-8 -*-
import importlib
from typing import Any

from .local_comfort.config import LocalComfortConfig

def get_calculator(name: str, version: str, config: Any):
    module_path = f".{name.lower()}.{version.lower()}"
    module_name = (f"{name.split('_')[0].capitalize()}"
                   f"{name.split('_')[1].capitalize()}"
                   f"Calculator")
    try:
        module = importlib.import_module(module_path, package='tscm.calculator')
        calculator_cls = getattr(module, module_name)
        return calculator_cls(config)
    except ImportError as e:
        raise e

__all__ = [
    "get_calculator",
    "LocalComfortConfig"
]