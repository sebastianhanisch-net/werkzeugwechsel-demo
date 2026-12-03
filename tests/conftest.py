"""Gemeinsame Fixtures: das Mini-Werkzeug (Zuwachs 1 oder 2, Bruch ab 5), an dem jede Einheit von Hand geprüft wird."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wzw_model import Modell, dichte_von_dict  # noqa: E402


@pytest.fixture
def mini_modell():
    """Mini-Werkzeug: Zuwachs 1 oder 2 (je 1/2), Bruch ab Verschleiß 5; eine Klasse."""
    return Modell(5, (dichte_von_dict({1: 0.5, 2: 0.5}, 5),), (1.0,))
