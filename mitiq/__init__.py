# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

from typing import TYPE_CHECKING, Any

# Quantum computer input/output.
from mitiq import typing as _typing
from mitiq.typing import Bitstring, MeasurementResult, QuantumResult

if TYPE_CHECKING:
    from mitiq.typing import QPROGRAM, SUPPORTED_PROGRAM_TYPES

# Utils
from mitiq.interface import compare_cost
from mitiq.utils import qem_methods
from mitiq import benchmarks

# Executors and observables.
from mitiq.executor import Executor
from mitiq.observable import PauliString, Observable

# About and version.
from importlib.metadata import version as _pkg_version
from mitiq._about import about
__version__ = _pkg_version("mitiq")

# QEM techniques.
from mitiq import cdr, ddd, lre, pec, pt, qse, raw, rem, zne

# Calibration
from mitiq.calibration import (
    Calibrator,
    execute_with_mitigation,
    ZNE_SETTINGS,
    Settings,
)


# QPROGRAM and SUPPORTED_PROGRAM_TYPES are re-exported lazily so that
# `import mitiq` doesn't trigger mitiq.typing to import every installed
# quantum SDK. See mitiq/typing.py for the actual deferred construction.
def __getattr__(name: str) -> Any:
    if name in ("QPROGRAM", "SUPPORTED_PROGRAM_TYPES"):
        return getattr(_typing, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return [*globals(), "QPROGRAM", "SUPPORTED_PROGRAM_TYPES"]
