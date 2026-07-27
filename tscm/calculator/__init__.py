# -*- coding: utf-8 -*-
import importlib
from typing import Any
from warnings import warn

from .local_comfort import LOCAL_COMFORT_CALCULATORS, LocalComfortConfig
from .overall_comfort import OVERALL_COMFORT_CALCULATORS, OverallComfortConfig


def _create(name, version, config, registry, default_version):
    if version not in registry:
        warn(
            f"Version '{version}' not found for {name}. "
            f"Using default version '{default_version}'.",
            UserWarning,
            stacklevel=3,
        )
        version = default_version
    return registry[version](config)


class Calculators:
    @staticmethod
    def local_comfort(version: str = 'v1', config: LocalComfortConfig | None = None):
        return _create(
            name='local comfort calculator',
            version=version,
            config=config,
            registry=LOCAL_COMFORT_CALCULATORS,
            default_version='v1'
        )

    @staticmethod
    def overall_comfort(version: str = 'v1', config: OverallComfortConfig | None = None):
        return _create(
            name='overall comfort calculator',
            version=version,
            config=config,
            registry=OVERALL_COMFORT_CALCULATORS,
            default_version='v1'
        )


__all__ = [
    "LocalComfortConfig",
    "OverallComfortConfig",
    "Calculators"
]
