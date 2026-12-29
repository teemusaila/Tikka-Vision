import numpy as np
import pytest

from tikka_vision import board, calibration, sim


def calibrate_scene(scene):
    return sim.calibrate(scene)


@pytest.fixture
def scene():
    return sim.Scene(seed=3)


@pytest.fixture
def cals(scene):
    return calibrate_scene(scene)
