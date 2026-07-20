# Copyright (C) Unitary Foundation
#
# This source code is licensed under the GPL license (v3) found in the
# LICENSE file in the root directory of this source tree.

"""Tests to make sure Mitiq works without optional packages like Qiskit,
pyQuil, etc.

Ideally these tests should touch all of Mitiq except for
mitiq.interface.mitiq_[package], where [package] is any supported package that
interfaces with Mitiq (see mitiq.SUPPORTED_PROGRAM_TYPES).
"""

import subprocess
import sys
from types import UnionType
from typing import Union, get_origin

from cirq import Circuit


def test_import():
    """Simple test that Mitiq can be imported without any (or all) supported
    program types.
    """
    import mitiq

    if get_origin(mitiq.QPROGRAM) in (Union, UnionType):
        assert (
            1  # cirq.Circuit is always supported.
            <= len(mitiq.QPROGRAM.__args__)  # All installed types.
            <= len(mitiq.SUPPORTED_PROGRAM_TYPES.keys())  # All types.
        )
    else:
        assert mitiq.QPROGRAM is Circuit


def test_import_does_not_eagerly_import_optional_frontends():
    """``import mitiq`` should not import any of the optional quantum SDKs
    (Qiskit, pyQuil, Braket, PennyLane, Qibo, ...), even when they are
    installed. They should only be imported once a user actually accesses
    ``mitiq.QPROGRAM``/``mitiq.SUPPORTED_PROGRAM_TYPES`` or converts a
    circuit from/to one of those frontends.

    See https://github.com/unitaryfoundation/mitiq/issues/2865.
    """
    optional_frontends = [
        "qiskit",
        "pyquil",
        "braket",
        "pennylane",
        "qibo",
        "openqasm3",
    ]
    # Run in a fresh interpreter so nothing else has imported these first.
    script = f"""
import sys
import mitiq

loaded = [p for p in {optional_frontends!r} if p in sys.modules]
print(",".join(loaded))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    imported = [pkg for pkg in result.stdout.strip().split(",") if pkg]
    assert imported == [], f"import mitiq eagerly imported: {imported}"


# TODO: More tests wanted!
